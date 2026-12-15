#Cancel my order
#duplicate charged on order

from dotenv import load_dotenv
# Load .env file
load_dotenv()
from pathlib import Path
import json
import re
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
import logging
from datetime import datetime
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from collections import defaultdict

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
PAYMENT_FILE = "payment.json"
MAX_TOOL_ROUNDS = 3  # safety cap on model -> tool -> model loops per customer message
MAX_HISTORY = 10     # how many earlier chat messages the agent reads
ASK_ORDER_ID = "Please share your order ID? Order Id format is ORD-5 digit number."
FALLBACK = "Request could not be completed. Please contact support"
ORDER_ID_ERROR = "A valid order id (for example ORD-48213) is required"


class PaymentDetail(BaseModel):
    payment_id: str = Field(description="Unique identity of Payment")
    order_id: str = Field(description="Unique identity of Order")
    payment_datetime: datetime = Field(description="Date and time of payment")
    amount_paid_cents: int = Field(description="Total amount paid for this order, in cents")
    currency: str = Field(description="Currency of paid order")
    status: str = Field(description="Order status - success, cancelled or refunded")

def load_payment_json():
    with open(DATA_DIR / PAYMENT_FILE ,encoding="utf-8") as f:
        payment_data = json.load(f)
        all_payments = defaultdict(list)
        for p in payment_data:
            all_payments[p["order_id"].upper()].append(PaymentDetail(**p))
        return all_payments

def save_payment_json(all_payments):
    flat_records = [
        p.model_dump(mode="json")
        for payments in all_payments.values()
        for p in payments
    ]
    with open(DATA_DIR / PAYMENT_FILE, "w", encoding="utf-8") as f:
        json.dump(flat_records, f, indent=2)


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
def cancel_order(order_id:str):
    ''' It will cancel exisiting order , if order is placed
    '''
    order_id = extract_order_id(order_id)
    if order_id is None:
        return json.dumps({"error": ORDER_ID_ERROR})
    #Since order is placed, payment will have order details
    all_payments = load_payment_json()
    payment_data = all_payments.get(order_id)
    if payment_data is None:
        return json.dumps({"error": "No order present for given order id"})

    active =[ p for p in payment_data  if p.status =='success']
    if not active:
        return json.dumps({"error": "No successfull order to cancel, order might be already cancelled or refunded."})
    for p in active:
        p.status='cancelled'

    save_payment_json(all_payments)

    return json.dumps(
                    {
                "order_id":order_id,
                "message":  "Your order is cancelled and will be refunded in 24 hours"
            })

@tool
def duplicate_order(order_id:str):
    ''' It will check if order is duplicate, if order is duplicate it will cancel one
    '''
    order_id = extract_order_id(order_id)
    if order_id is None:
        return json.dumps({"error": ORDER_ID_ERROR})
    #Since order is placed, payment will have order details
    all_payments = load_payment_json()
    payment_data = all_payments.get(order_id)
    if payment_data is None:
        return json.dumps({"error": "No order present for given order id"})
    active = [p for p in payment_data if p.status == "success"]
    if len(active)<2:
        return json.dumps(
                            {
                        "order_id":order_id,
                        "message":  "There is not duplicated order present for given order id."
                    })

    active.sort(key=lambda p:p.payment_datetime)
    for idx,row in enumerate(active):
        if idx>0:
            active[idx].status = "cancelled"

    save_payment_json(all_payments)

    return json.dumps({
        "order_id": order_id,
        "message": "Duplicate payment(s) found and cancelled; a refund will be issued in 24 hours"
    })



TOOLS = [cancel_order , duplicate_order]
TOOL_MAP = {'cancel_order': cancel_order,
            'duplicate_order': duplicate_order
            }

PaymentBilling_system_prompt ="""You are the Payment and Billing agent for an online store. You only handle two things:
1. Cancelling an order the customer placed.
2. Fixing a duplicate payment (the customer was charged twice for the same order).

Use your tools:
cancel_order : It will cancel the order which was placed.
duplicate_order : It will verify if duplicate order is present and cancel multiple order and keep only single order.

Rules:
- The order id is already given in the message (format ORD-12345). Use it exactly. Never invent or change it.
- Only call a tool when the customer's message clearly asks for it.
- For anything else (failed payments, refund status, invoices, discounts, changing a payment method), say you can only help with cancelling orders and duplicate payments here.
- Report what the tool result says. Do not promise anything it did not say.
Keep replies short, polite and clear."""


class PaymentBillingAgent:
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

        messages = [SystemMessage(content=PaymentBilling_system_prompt)]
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