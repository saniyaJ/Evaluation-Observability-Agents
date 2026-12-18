"""
Delivery Issue Agent
--------------------
Handles four kinds of delivery problems for the ecommerce support system:

  1. Order not delivered -> track_order             (reads delivery_info.json)
  2. Wrong product       -> report_wrong_product    (compares with orders.json, escalates on mismatch)
  3. Product broken      -> report_broken_product   (compares with orders.json, escalates)
  4. Missing item        -> report_missing_item     (compares with orders.json, escalates)

Every tool starts the same way, through _get_verified_order(): extract_order_id()
pulls the id out of what the LLM passed (None -> error), then the id is verified
against orders.json (not found -> error) before anything else happens.

Escalation goes through escalate_to_human(), which builds a dummy ticket in
data/tickets.json (see escalationHuman.py). When the real human-agent exists,
replace the body of create_ticket() there.
"""
import os 
from dotenv import load_dotenv
# Load .env file
load_dotenv()

import json
import re
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
import logging
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from escalationHuman import create_ticket, ticket_reply
from observability import make_warning

# --------------------------------------------------------------------------
# Config - point DATA_DIR at the folder that holds your JSON files
# --------------------------------------------------------------------------

 # Create log filename with timestamp
log_filename = f'logs/dataloader_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
    # Log to console
    logging.StreamHandler(),
    # Log to file
    logging.FileHandler(log_filename)  # ← Creates this file
    ]
)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"


ORDERS_FILE = "orders.json"
DELIVERY_FILE = "delivery_info.json"
MODEL_NAME = "gpt-4o-mini"
MAX_TOOL_ROUNDS = 3  # safety cap on model -> tool -> model loops per customer message
MAX_HISTORY = 10     # how many earlier chat messages the agent reads
ASK_ORDER_ID = "Please share your order ID? Order Id format is ORD-5 digit number."
FALLBACK = "Request could not be completed. Please contact support"
ORDER_ID_ERROR = "A valid order id (for example ORD-48213) is required"
# warning code:
ITEM_NOT_IN_ORDER = "item_not_in_order"    
NO_WRONG_PRODUCT = "no_wrong_product"   
ORDER_NOT_FOUND ="no_order_found"

# --------------------------------------------------------------------------
# Data helpers
# --------------------------------------------------------------------------
def _load_json(filename):
    with open(DATA_DIR / filename, encoding="utf-8") as f:
        return json.load(f)



def extract_order_id(text: str) -> str | None:
    """Find an order id in `text` and return it as 'ORD-12345', or None.

    Accepts ORD-12345, ord-12345, ORD 12345, ord 12345, ORD12345, ORD_12345,
    or a bare number of 5+ digits (12345).
    """
    if not isinstance(text, str):  # the LLM can pass None or a number
        return None
    match = re.search(r"\bORD[\s_-]*(\d+)\b", text, re.IGNORECASE)
    if match:
        return f"ORD-{match.group(1)}"
    match = re.search(r"\b\d{5,}\b", text)
    if match:
        return f"ORD-{match.group(0)}"
    return None




def _latest_event(order_id):
    """Most recent tracking event for the order (by reached_date), or None."""
    events = [e for e in _load_json(DELIVERY_FILE) if e["order_id"].upper() == order_id.upper()]
    if not events:
        return None
    return max(events, key=lambda e: datetime.fromisoformat(e["reached_date"]))


def _get_verified_order(order_id):
    """Step 1: pull the order id out of what the LLM passed (None -> error).
    Step 2: verify it exists in orders.json (not found -> error).
    Returns (order, None) on success, or (None, error_payload) on failure."""
    extracted = extract_order_id(order_id)
    if extracted is None:
        return None, {"error": ORDER_ID_ERROR}
    order = next((o for o in _load_json(ORDERS_FILE) if o["order_id"].upper() == extracted), None)
    if order is None:
        return None, {
            "error": f"No order found with id {extracted}. Ask the customer to double-check it.",
            "warnings":[make_warning(
                ORDER_NOT_FOUND,
                "No order found",
                detail={"order_id_sent": order_id},
            )],
        }
    return order, None


# --------------------------------------------------------------------------
# Matching what the customer says against product_name in orders.json
# --------------------------------------------------------------------------


def _tokens(text):
    _STOPWORDS = {"a", "an", "the", "of", "in", "my", "and", "with", "for", "size"}
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


def _word_in_name(word, name_tokens):
    """True if `word` equals, or is very close to, one of the product-name words.
    The closeness check lets 'tshirt' match 'shirt' and 'socks' match 'sock'."""
    return any(
        word == n or SequenceMatcher(None, word, n).ratio() >= 0.8
        for n in name_tokens
    )


def _match_ordered_item(description, products):
    """Return the ordered product whose product_name covers EVERY meaningful word
    of the customer's description, else None.
    Example: 'black t-shirt' matches 'Black Cotton T-Shirt (M)',
             'blue hoodie' matches nothing in that order."""
    wanted = _tokens(description)
    if not wanted:
        return None
    best, best_score = None, 0.0
    for product in products:
        name_tokens = _tokens(product["product_name"])
        if all(_word_in_name(w, name_tokens) for w in wanted):
            score = len(wanted) / len(name_tokens)  # prefer the closest-sized match
            if score > best_score:
                best, best_score = product, score
    return best




def _explain_no_match(description, products):
    """Why one piece of customer text matched no ordered product (evidence for the warning).
    "found_in_no_product" are the customer's words that match no word of any product name:
      - words like "broken" or "piece"  -> the model passed the damage, not a product name
      - a real product word             -> a spelling the matcher did not accept, or not ordered
      - an empty list                   -> every word exists, but not all in ONE product name"""
    words = _tokens(description)
    name_tokens = [_tokens(p["product_name"]) for p in products]
    return {
        "customer_said": description,
        "words": words,
        "found_in_no_product": [w for w in words if not any(_word_in_name(w, t) for t in name_tokens)],
    }


# --------------------------------------------------------------------------
# Escalation (DUMMY ticket)
# --------------------------------------------------------------------------
def escalate_to_human(order_id, issue_type, details):
    """Divert the case to the human agent.

    DUMMY: builds a ticket and stores it in data/tickets.json. The returned
    payload carries the ticket id, so the customer can be told what it is.
    """
    ticket = create_ticket(
        source="agent",
        category="tool_escalation",
        reason=f"{issue_type} reported through the delivery tools",
        order_id=order_id,
        issue_type=issue_type,
        details=details,
    )
    payload = {
        "handoff_to": "human_agent",
        "ticket_id": ticket["ticket_id"],
        "order_id": order_id,
        "issue_type": issue_type,
        "details": details,
    }
    return payload


# --------------------------------------------------------------------------
# Shared checks for the wrong / broken / missing tools
# --------------------------------------------------------------------------
def _check_items(items, items_name):
    if (
        not isinstance(items, list)
        or not items
        or not all(isinstance(i, str) and i.strip() for i in items)
    ):
        return {"error": f"{items_name} is required: give at least one product name"}
    return None


def _tracking_status(order_id):
    """Latest tracking status (e.g. 'Transit', 'Delivered'). It does not block
    escalation - it is passed to the human agent as context."""
    event = _latest_event(order_id)
    return event["status"] if event else "No tracking updates yet"


def _report_item_issue(order_id, items, items_name, issue_type):
    """Used by the broken-product and missing-item tools: verify each product the
    customer names against orders.json and escalate if at least one is in the order."""
    order, problem = _get_verified_order(order_id)
    if problem:
        return json.dumps(problem)
    problem = _check_items(items, items_name)
    if problem:
        return json.dumps(problem)
    order_id = order["order_id"]

    verified, not_in_order = {}, []
    for text in items:
        product = _match_ordered_item(text, order["products"])
        if product:
            verified[product["product_id"]] = {
                "customer_said": text,
                "product_id": product["product_id"],
                "product_name": product["product_name"],
                "ordered_quantity": product["quantity"],
            }
        else:
            not_in_order.append(text)

    result = {
        "order_id": order_id,
        "verified_items": list(verified.values()),
        "not_in_order": not_in_order,
    }
    if not verified:
        ordered_names = [p["product_name"] for p in order["products"]]
        result.update(
            escalated=False,
            ordered_items=ordered_names,
            message=(
                "None of the products the customer named are in this order. Tell "
                "them what the order contains and ask which product they mean."
            ),
            # for the trace, not the model: the trace records this result as it is, and the agent
            # loop removes "warnings" before the model sees it
            warnings=[make_warning(
                ITEM_NOT_IN_ORDER,
                "none of the item names matched the order",
                detail={
                    "issue_type": issue_type,
                    "ordered_items": ordered_names,
                    "items": [_explain_no_match(text, order["products"]) for text in not_in_order],
                },
            )],
        )
    else:
        result.update(
            escalated=True,
            handoff=escalate_to_human(
                order_id,
                issue_type,
                {
                    "verified_items": list(verified.values()),
                    "not_in_order": not_in_order,
                    "delivery_status": _tracking_status(order_id),
                },
            ),
        )
    return json.dumps(result)


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------
_STATUS_TEXT = {
    "Transit": "in transit",
    "Out for delivery": "out for delivery",
    "Delivered": "delivered",
}


@tool
def track_order(order_id: str) -> str:
    """Check where an order is. Use when the customer says their order has not
    arrived or asks about its delivery status. Returns the status (in transit,
    out for delivery or delivered) and, if delivered, the location it was
    delivered to."""
    order, problem = _get_verified_order(order_id)
    if problem:
        return json.dumps(problem)
    order_id = order["order_id"]

    event = _latest_event(order_id)
    if event is None:
        return json.dumps({
            "order_id": order_id,
            "status": "no tracking updates yet",
            "expected_delivery_date": order["expected_delivery_date"],
            "message": (
                "The order exists but has no tracking updates yet, so it may not "
                "have shipped. Tell the customer this."
            ),
        })

    result = {
        "order_id": order_id,
        "status": _STATUS_TEXT.get(event["status"], event["status"]),
    
        
    }
    if event["status"] == "Delivered":
        result["delivered_location"] = event["reached_location"]
        result["delivered_date"] = event["reached_date"]
    else:
        result["next_destination"] = event["next_destination"]
        result["expected_delivery_date"] = event["expected_delivery_date"]
    return json.dumps(result)


@tool
def report_wrong_product(order_id: str, received_items: list[str]) -> str:
    """Use when the customer says they received the wrong product. Pass the order
    id and short names of the product(s) they actually received (for example
    'blue hoodie'), not whole sentences. The tool compares them with what the
    order contains and escalates to a human agent if they do not match."""
    order, problem = _get_verified_order(order_id)
    if problem:
        return json.dumps(problem)
    problem = _check_items(received_items, "received_items")
    if problem:
        return json.dumps(problem)
    order_id = order["order_id"]

    ordered_names = [p["product_name"] for p in order["products"]]
    unexpected = [
        text for text in received_items
        if _match_ordered_item(text, order["products"]) is None
    ]

    if not unexpected:
        return json.dumps({
            "order_id": order_id,
            "wrong_product": False,
            "escalated": False,
            "ordered_items": ordered_names,
            "message": (
                "What the customer says they received matches the order. Tell them "
                "so and ask what looks wrong."
            ),
            
            # for the trace, not the model: the trace records this result as it is, and the agent
            # loop removes "warnings" before the model sees it
            "warnings":[make_warning(
                NO_WRONG_PRODUCT,
                "No Wrong product passed",
                detail={
                    "ordered_items": ordered_names,
                    "described_items": received_items,
                },
            )],
                        
         
        })

    handoff = escalate_to_human(
        order_id,
        "wrong_product",
        {
            "ordered_items": ordered_names,
            "received_items": received_items,
            "unexpected_items": unexpected,
            "delivery_status": _tracking_status(order_id),
        },
    )
    return json.dumps({
        "order_id": order_id,
        "wrong_product": True,
        "unexpected_items": unexpected,
        "ordered_items": ordered_names,
        "escalated": True,
        "handoff": handoff,
    })


@tool
def report_broken_product(order_id: str, broken_items: list[str]) -> str:
    """Use when the customer says a product arrived broken or damaged. Pass the
    order id and short names of the broken product(s) (for example 'running
    shoes'). The tool verifies them against the order and escalates to a human
    agent."""
    return _report_item_issue(order_id, broken_items, "broken_items", "broken_product")


@tool
def report_missing_item(order_id: str, missing_items: list[str]) -> str:
    """Use when the customer says something was missing from their delivery. Pass
    the order id and short names of the missing product(s) (for example 'cotton
    socks'). The tool verifies them against the order and escalates to a human
    agent."""
    return _report_item_issue(order_id, missing_items, "missing_items", "missing_item")


TOOLS = [track_order, report_wrong_product, report_broken_product, report_missing_item]
TOOL_MAP = {t.name: t for t in TOOLS}

# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
DELIVERY_ISSUE_SYSTEM_PROMPT = """You are the Delivery Issue Agent for an online store. You only handle delivery problems.

Use your tools for these issues:
- Order not delivered / "where is my order": track_order
- Wrong product delivered: report_wrong_product
- Product arrived broken: report_broken_product
- Item missing from the delivery: report_missing_item

Rules:
- The order id is already given in the message (format ORD-12345). Use it exactly. Never invent or change it.
- For wrong, broken or missing items, also ask which product(s) are involved before calling a tool.
- For wrong, broken or missing items, always call the matching tool whatever the tracking status is. The tool decides whether to escalate, not you.
- Tracking: say the status in plain words. If it is delivered, say where it was delivered.
- If a tool says the products do not match the order, tell the customer what the order contains and ask what they mean.
- If a tool result says escalated is true, tell the customer their case has been passed to a human support agent and give the ticket_id from the tool result. Do not promise a refund, a replacement or a time frame.
- For anything that is not a delivery issue (payments, cancellations, etc.), say you can only help with delivery issues here.
Keep replies short, polite and clear."""


def _pick_handoff(tool_result):
    """If a tool result says it escalated, return its hand-off payload, else None."""
    try:
        data = json.loads(tool_result)
    except (TypeError, ValueError):
        return None
    if isinstance(data, dict) and data.get("escalated") and data.get("handoff"):
        return data["handoff"]
    return None


def _without_warnings(tool_result):
    """The tool result as the MODEL should see it: without the "warnings" list.

    A tool reports a problem by adding "warnings" (see observability.make_warning) to its JSON result.
    The trace records every tool result exactly as the tool returned it, so the warning shows on that
    tool's step there. The model gets the result without it. A result that is not a JSON object, or has
    no "warnings", comes back unchanged."""
    try:
        data = json.loads(tool_result)
    except (TypeError, ValueError):
        return tool_result
    if not isinstance(data, dict) or "warnings" not in data:
        return tool_result
    del data["warnings"]
    return json.dumps(data)


class DeliveryIssueAgent:
    """Stateless: the caller keeps the chat history and the order id (shared
    state) and passes them in. run() returns a dict:
        {"reply": str, "order_id": str | None, "escalation": dict | None}
    "escalation" is None for a normal answer. Otherwise it is a hand-off payload:
    with a "ticket_id" when a ticket already exists, without one when the caller
    still has to create the ticket (e.g. the model ran out of tool rounds)."""

    def __init__(self, model_name=MODEL_NAME):
        # bind_tools is what lets the model ask for a tool (ai_msg.tool_calls)
        self.llm = ChatOpenAI(
            model=model_name, temperature=0, max_completion_tokens=500
        ).bind_tools(TOOLS)

    def run(self, query: str, history=None, order_id: str | None = None) -> dict:
        found = extract_order_id(query) or order_id  # an id in the message wins
        if not found:
            return {"reply": ASK_ORDER_ID, "order_id": None, "escalation": None}

        messages = [SystemMessage(content=DELIVERY_ISSUE_SYSTEM_PROMPT)]
        messages += list(history or [])[-MAX_HISTORY:]
        messages.append(HumanMessage(content=f"Order Id: {found} \nCustomer message: {query} "))

        escalation = None
        for _ in range(MAX_TOOL_ROUNDS):
            ai_msg = self.llm.invoke(messages)
            messages.append(ai_msg)

            if not ai_msg.tool_calls:  # no tool needed -> this is the final answer
                reply = ai_msg.content
                if escalation and escalation["ticket_id"] not in reply:
                    # never rely on the model to mention the ticket id
                    reply += f"\n\nYour ticket ID is {escalation['ticket_id']}."
                return {"reply": reply, "order_id": found, "escalation": escalation}

            for call in ai_msg.tool_calls:
                tool_fn = TOOL_MAP.get(call["name"])
                try:
                    if tool_fn is None:
                        raise ValueError(f"unknown tool {call['name']}")
                    result = tool_fn.invoke(call["args"])
                except Exception as exc:  # keep the conversation alive on a bad tool call
                    result = json.dumps({"error": f"Tool call failed: {exc}"})
                result = _without_warnings(result)   # the model never sees the warnings
                escalation = _pick_handoff(result) or escalation
                messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

        if escalation:  # a tool already made a ticket, so tell the customer about it
            return {"reply": ticket_reply(escalation["ticket_id"]), "order_id": found, "escalation": escalation}
        failure = {
            "handoff_to": "human_agent",
            "order_id": found,
            "issue_type": "agent_failure",
            "details": {"reason": "tool loop limit reached"},
        }
        return {"reply": FALLBACK, "order_id": found, "escalation": failure}
