from dotenv import load_dotenv
# Load .env file
load_dotenv()
from pathlib import Path
import json
import re
from collections import defaultdict
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import logging
from datetime import date, datetime
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool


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
ORDER_FILE = "orders.json"
DELIVERY_FILE = "delivery_info.json"
MAX_TOOL_ROUNDS = 3  # safety cap on model -> tool -> model loops per customer message
MAX_HISTORY = 10     # how many earlier chat messages the agent reads
ASK_ORDER_ID = "Please share your order ID? Order Id format is ORD-5 digit number."
FALLBACK = "Request could not be completed. Please contact support"
ORDER_ID_ERROR = "A valid order id (for example ORD-48213) is required"


FetchOrder_system_prompt = """You are the Order Details agent for an online store. You answer questions about an existing order.
Use your tools:
fetch_order_details : when the order was placed, products ordered (name, quantity, unit price), amount paid, currency and expected delivery date.
fetch_delivery_info : where the order is now, its status and its tracking history.

Rules:
- The order id is already given in the message (format ORD-12345). Use it exactly. Never invent or change it.
- Amounts are stored in cents. Show them as dollars and cents with the currency (3899 cents USD is 38.99 USD).
- For "where is my order": first give the latest location, then the history, then the expected delivery date. Say the status in plain words (in transit, out for delivery, delivered).
- If there are no tracking updates yet, say so and give the expected delivery date.
- You only look up information. For delivery problems (late, wrong, broken or missing items), payments or cancellations, say you can only help with order details and tracking here.
Keep replies short, polite and clear."""


# --------------------------------------------------------------------------
# Models - field names match the keys in the JSON files exactly
# --------------------------------------------------------------------------
class Product(BaseModel):
    product_id: str = Field(description="Unique identity of product")
    product_name: str = Field(description="Name of product")
    quantity: int = Field(description="Quantity product is bought")
    unit_price_cents: int = Field(description="Unit price of product, in cents")

class OrderDetail(BaseModel):
    order_id: str = Field(description="Unique identity of Order")
    customer_id: str = Field(description="Unique identity of Customer")
    order_date: datetime = Field(description="Date order was placed")
    amount_paid_cents: int = Field(description="Total amount paid for this order, in cents")
    currency: str = Field(description="Currency of paid order")
    expected_delivery_date: date = Field(description="Expected Date order will arrive")
    products: list[Product] = Field(description="Detail list of product ordered")

class DeliveryDetail(BaseModel):
    order_id: str = Field(description="Unique identity of Order")
    reached_location: str = Field(description="Current location order has reached")
    reached_date: datetime = Field(description="Date order reached the location")
    next_destination: str | None = Field(default=None, description="Next location order will go. If None means reached.")
    expected_delivery_date: date = Field(description="Expected Date order will arrive")
    status: str = Field(description="Transit, Out for delivery or Delivered")


def load_order_json():
    with open(DATA_DIR / ORDER_FILE, encoding="utf-8") as f:
        orders = json.load(f)
    return {o["order_id"].upper(): OrderDetail(**o) for o in orders}

def load_delivery_json():
    events = defaultdict(list)
    with open(DATA_DIR / DELIVERY_FILE, encoding="utf-8") as f:
        deliveries = json.load(f)
    for record in deliveries:
        event = DeliveryDetail(**record)
        events[event.order_id.upper()].append(event)
    return events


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


@tool
def fetch_order_details(order_id: str):
    """
        Fetches order details and product ordered in it.
    """
    extracted = extract_order_id(order_id)
    if extracted is None:
        return json.dumps({"error": ORDER_ID_ERROR})
    order = load_order_json().get(extracted)
    if order is None:
        return json.dumps({"error": f"No order found with id {extracted}. Ask the customer to double-check it."})
    return order.model_dump_json()

@tool
def fetch_delivery_info(order_id: str):
    """
        To track delivery status of order , it fetches complete history of order and expected arrival date
    """
    extracted = extract_order_id(order_id)
    if extracted is None:
        return json.dumps({"error": ORDER_ID_ERROR})
    order = load_order_json().get(extracted)
    if order is None:
        return json.dumps({"error": f"No order found with id {extracted}. Ask the customer to double-check it."})

    delivery = load_delivery_json().get(extracted)
    if not delivery:
        return json.dumps({
            "order_id": extracted,
            "status": "No delivery events recorded yet",
            "current_location": "",
            "reached_date": "",
            "expected_delivery_date": order.expected_delivery_date.isoformat(),
            "history": [],
        })
    history = sorted(delivery, key=lambda e: e.reached_date)
    latest = history[-1]
    return json.dumps({
        "order_id": extracted,
        "status": latest.status,
        "current_location": latest.reached_location,
        "reached_date": latest.reached_date.isoformat(),
        "next_destination": latest.next_destination,
        "expected_delivery_date": latest.expected_delivery_date.isoformat(),
        "history": [event.model_dump(mode="json") for event in history],
    })

TOOLS = [fetch_order_details, fetch_delivery_info]
TOOL_MAP = {'fetch_order_details': fetch_order_details,
            'fetch_delivery_info': fetch_delivery_info
            }


class FetchOrderAgent:
    """Stateless: the caller keeps the chat history and the order id (shared
    state) and passes them in. run() returns a dict:
        {"reply": str, "order_id": str | None, "escalation": dict | None}
    "escalation" is None for a normal answer. Otherwise it is a hand-off payload:
    with a "ticket_id" when a ticket already exists, without one when the caller
    still has to create the ticket (e.g. the model ran out of tool rounds)."""

    def __init__(self, model_name="gpt-4o-mini"):
        # bind_tools is what lets the model ask for a tool (ai_msg.tool_calls)
        self.llm = ChatOpenAI(
            model=model_name, temperature=0, max_completion_tokens=500
        ).bind_tools(TOOLS)

    def run(self, query: str, history=None, order_id: str | None = None) -> dict:
        found = extract_order_id(query) or order_id  # an id in the message wins
        if not found:
            return {"reply": ASK_ORDER_ID, "order_id": None, "escalation": None}

        messages = [SystemMessage(content=FetchOrder_system_prompt)]
        messages += list(history or [])[-MAX_HISTORY:]
        messages.append(HumanMessage(content=f"Order Id: {found} \nCustomer message: {query} "))

        for _ in range(MAX_TOOL_ROUNDS):
            ai_msg = self.llm.invoke(messages)
            messages.append(ai_msg)

            if not ai_msg.tool_calls:  # no tool needed -> this is the final answer
                return {"reply": ai_msg.content, "order_id": found, "escalation": None}

            for call in ai_msg.tool_calls:
                tool_fn = TOOL_MAP.get(call["name"])
                try:
                    if tool_fn is None:
                        raise ValueError(f"unknown tool {call['name']}")
                    result = tool_fn.invoke(call["args"])
                except Exception as exc:  # keep the conversation alive on a bad tool call
                    result = json.dumps({"error": f"Tool call failed: {exc}"})
                messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

        # the model kept asking for tools: hand the case to a human
        failure = {
            "handoff_to": "human_agent",
            "order_id": found,
            "issue_type": "agent_failure",
            "details": {"reason": "tool loop limit reached"},
        }
        return {"reply": FALLBACK, "order_id": found, "escalation": failure}