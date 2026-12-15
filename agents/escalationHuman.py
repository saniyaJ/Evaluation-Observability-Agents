"""
Escalation
------------------
Everything that goes to a human ends up here as a ticket.

  create_ticket()          builds a ticket, appends it to data/tickets.json
                           and returns it (the ticket id is TKT-10001, TKT-10002 ...)
  update_ticket()          adds or changes fields of a stored ticket
  ticket_reply()           the safe message the customer gets (ticket id, no promises)
  EscalationHumanAgent     router-level entry point: severe / unknown messages, and
                           agent failures that have no ticket yet

Two entry points, one ticket format:
  1. router / failure -> EscalationHumanAgent.run()   (source = "router" or "agent")
  2. a delivery tool  -> deliveryIssue.escalate_to_human() -> create_ticket()

When a real human-agent system exists, replace the body of create_ticket() only.
"""
import json
import re
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
TICKET_FILE = "tickets.json"
FIRST_TICKET_NUMBER = 10001
MAX_TICKET_MESSAGES = 10     # earlier chat messages stored on a ticket
MAX_MESSAGE_CHARS = 500     # each stored message is cut to this length


def extract_order_id(text: str) -> str | None:
    """Find an order id in `text` and return it as 'ORD-12345', or None.

    Accepts ORD-12345, ord-12345, ORD 12345, ord 12345, ORD12345, ORD_12345,
    or a bare number of 5+ digits (12345).
    """
    if not isinstance(text, str):
        return None
    match = re.search(r"\bORD[\s_-]*(\d+)\b", text, re.IGNORECASE)
    if match:
        return f"ORD-{match.group(1)}"
    match = re.search(r"\b\d{5,}\b", text)
    if match:
        return f"ORD-{match.group(0)}"
    return None


# --------------------------------------------------------------------------
# Ticket store (a JSON file holding a list of tickets)
# --------------------------------------------------------------------------
def _load_tickets() -> list:
    path = DATA_DIR / TICKET_FILE
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_tickets(tickets: list) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / TICKET_FILE
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:  # write fully, then swap in
        json.dump(tickets, f, indent=2)
    tmp_path.replace(path)


def _next_ticket_id(tickets: list) -> str:
    numbers = [
        int(t["ticket_id"].split("-")[1])
        for t in tickets
        if re.fullmatch(r"TKT-\d+", str(t.get("ticket_id", "")))
    ]
    return f"TKT-{max(numbers, default=FIRST_TICKET_NUMBER - 1) + 1}"


def format_recent_messages(history) -> list[dict]:
    """Last few chat messages as plain dicts, for storing on a ticket."""
    recent = []
    for m in list(history or [])[-MAX_TICKET_MESSAGES:]:
        role = "customer" if getattr(m, "type", "") == "human" else "agent"
        recent.append({"role": role, "text": str(m.content)[:MAX_MESSAGE_CHARS]})
    return recent


def create_ticket(
    *,
    source: str,                 # "router" or "agent"
    category: str,               # why: severity_rule, low_confidence, tool_escalation, agent_failure ...
    reason: str,                 # one sentence for the human reading the ticket
    order_id: str | None = None,
    issue_type: str = "escalation",
    customer_message: str = "",
    thread_id: str | None = None,
    recent_messages: list | None = None,
    details: dict | None = None,
) -> dict:
    """Build a ticket, append it to tickets.json and return it."""
    tickets = _load_tickets()
    ticket = {
        "ticket_id": _next_ticket_id(tickets),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "open",
        "source": source,
        "category": category,
        "reason": reason,
        "order_id": order_id,
        "issue_type": issue_type,
        "customer_message": customer_message,
        "thread_id": thread_id,
        "recent_messages": recent_messages or [],
        "details": details or {},
    }
    tickets.append(ticket)
    _save_tickets(tickets)
    return ticket


def update_ticket(ticket_id: str, **fields) -> dict | None:
    """Set fields on a stored ticket. Returns the updated ticket, or None if not found."""
    tickets = _load_tickets()
    for ticket in tickets:
        if ticket["ticket_id"] == ticket_id:
            ticket.update(fields)
            _save_tickets(tickets)
            return ticket
    return None


def ticket_reply(ticket_id: str) -> str:
    """What the customer is told. It gives the ticket id and promises nothing
    (no refund, no replacement, no time frame)."""
    return (
        "I'm sorry for the trouble. I've passed your case to our support team, "
        f"and your ticket ID is {ticket_id}. A member of the team will review it. "
        "Please keep this ticket ID for reference."
    )


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
class EscalationHumanAgent:
    """No LLM: the reply is a fixed, safe template, so it can never promise
    something it should not. run() returns the same dict as the other agents:
        {"reply": str, "order_id": str | None, "escalation": <the ticket>}
    """

    def run(
        self,
        query: str,
        history=None,
        order_id: str | None = None,
        thread_id: str | None = None,
        source: str = "router",
        category: str = "model",
        reason: str = "",
        issue_type: str = "escalation",
        details: dict | None = None,
    ) -> dict:
        found = extract_order_id(query) or order_id  # an id in the message wins
        ticket = create_ticket(
            source=source,
            category=category,
            reason=reason or "Escalated to a human agent",
            order_id=found,
            issue_type=issue_type,
            customer_message=query,
            thread_id=thread_id,
            recent_messages=format_recent_messages(history),
            details=details,
        )
        return {
            "reply": ticket_reply(ticket["ticket_id"]),
            "order_id": found,
            "escalation": ticket,
        }