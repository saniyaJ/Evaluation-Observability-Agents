"""
This is graph of connecting all agents.
--------------------------
One run = one customer message:

    START -> router -> order_details | payment_billing | delivery_issue | escalation
                          |                 (agent answers)                  |
                          +-> escalation (only if the agent failed, no ticket) |
                                                     -> finalize -> END

The graph keeps the shared state between runs (checkpointer, keyed by
thread_id): chat history, the order id and the last route. The agents are
stateless; this file passes them history and order id and saves what they return.

Escalation, two entry points, one ticket format (escalationHuman.py):
  - router sends the message to "escalation" (severe / unknown / low confidence / error)
  - an agent fails or runs out of tool rounds and returns an escalation payload
    without a ticket id -> the escalation node makes the ticket
A delivery tool that escalates has already made its own ticket, so the graph
does not make a second one; finalize only adds the customer message and thread id to it.
"""
import logging
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from deliveryIssue import DeliveryIssueAgent
from escalationHuman import (
    EscalationHumanAgent,
    format_recent_messages,ticket_reply,
    update_ticket,
)
from orderDetails import FetchOrderAgent
from paymentBilling import PaymentBillingAgent
from routing import ContentRouter
from guardrail import guard
from observability import trace_request
logger = logging.getLogger(__name__)

FALLBACK_REPLY = "Request could not be completed. Please contact support"
AGENT_NAMES = ["order_details", "payment_billing", "delivery_issue"]
INPUT_REFUSAL = (
    "I'm sorry, I can't help with that request. If you need help with an order, "
    "a payment or a delivery, please tell me what you need and include your order ID."
)

class SupportState(TypedDict, total=False):
    query: str                                        # the customer's newest message (the only input)
    messages: Annotated[list[BaseMessage], add_messages]  # finished turns: customer text + reply
    order_id: str | None                              # last order id seen in this conversation
    route: str                                        # route chosen for this message
    last_route: str | None                            # last non-escalation route, for follow-ups
    decision: dict                                    # router decision (reason, confidence, source)
    reply: str                                        # what the customer is told
    escalation: dict | None                           # hand-off payload or ticket, if any
    ticket_id: str | None
    guard: dict                                       # guard findings for this run: {"input": [...], "output": [...]}
    output_blocked: bool                              # output guard held the reply back and no ticket exists yet

def _blocking(results) -> list:
    """Failed checks that are serious enough to block (risk_level >= 2)."""
    return [r for r in (results or []) if not r.passed and r.risk_level >= 2]


def _describe(results) -> list[dict]:
    return [{"risk_level": r.risk_level, "reason": r.reason} for r in (results or [])]


def _record_outcome(trace, state: dict) -> None:
    """Put the result of one run on the trace: what was said, where it went, and four scores."""
    route = state.get("route") or "unknown"
    output_blocked = any(d.get("risk_level", 0) >= 2 for d in (state.get("guard") or {}).get("output", []))
    trace.set_output(state.get("reply", ""))
    trace.set_metadata({
        "route": route,
        "order_id": state.get("order_id"),
        "ticket_id": state.get("ticket_id"),
    })
    trace.score("route", route)                                   # which agent handled it
    trace.score("input_blocked", route == "blocked")
    trace.score("output_blocked", output_blocked)
    trace.score("ticket_created", bool(state.get("ticket_id")))


def _thread_id(config: RunnableConfig | None):
    return ((config or {}).get("configurable") or {}).get("thread_id")


def build_graph(
    router=None,
    order_agent=None,
    payment_agent=None,
    delivery_agent=None,
    escalation_agent=None,
    checkpointer=None,
):
    """Build and compile the graph. Any piece can be passed in (used by tests)."""
    router = router or ContentRouter()
    agents = {
        "order_details": order_agent or FetchOrderAgent(),
        "payment_billing": payment_agent or PaymentBillingAgent(),
        "delivery_issue": delivery_agent or DeliveryIssueAgent(),
    }
    escalation_agent = escalation_agent or EscalationHumanAgent()

    # ---------------- input guard node (before the router)
    def input_guard_node(state: SupportState):
        try:
            results = guard.input_check(state["query"])
        except Exception:  # fail open: the router still has its own rules
            logger.exception("input guard crashed, allowing input")
            results = []
        blocking = _blocking(results)
        update = {
            # everything that belongs to a single run is reset here, because a blocked
            # run never reaches the router
            "route": "blocked" if blocking else "",
            "reply": INPUT_REFUSAL if blocking else "",
            "escalation": None,
            "ticket_id": None,
            "output_blocked": False,
            "guard": {"input": _describe(results), "output": []},
        }
        if blocking:
            logger.warning("input blocked: %s", _describe(blocking))
        return update
    
    # ---------------- router node
    def router_node(state: SupportState):
        try:
            decision = router.run(
                state["query"],
                history=state.get("messages", []),
                last_route=state.get("last_route"),
            ).model_dump()
        except Exception as exc:  # the router should never raise, but never let it stop a run
            logger.exception("router failed")
            decision = {
                "reason": f"Router failed: {exc}",
                "route": "escalation",
                "confidence": 0.0,
                "source": "api_error",
            }
        # reset everything that belongs to a single run
        return {
            "route": decision["route"],
            "decision": decision,
            "reply": "",
            "escalation": None,
            "ticket_id": None,
        }

    # ---------------- agent nodes
    def make_agent_node(name, agent):
        def agent_node(state: SupportState):
            try:
                result = agent.run(
                    state["query"],
                    history=state.get("messages", []),
                    order_id=state.get("order_id"),
                )
            except Exception as exc:  # LLM / API failure: hand the case to a human
                logger.exception("agent %s failed", name)
                return {
                    "reply": FALLBACK_REPLY,
                    "last_route": name,
                    "escalation": {
                        "handoff_to": "human_agent",
                        "order_id": state.get("order_id"),
                        "issue_type": "agent_error",
                        "details": {"agent": name, "error": str(exc)},
                    },
                }
            update = {
                "reply": result["reply"],
                "last_route": name,
                "escalation": result.get("escalation"),
            }
            if result.get("order_id"):  # keep the stored id when the agent did not find one
                update["order_id"] = result["order_id"]
            ticket_id = (result.get("escalation") or {}).get("ticket_id")
            if ticket_id:
                update["ticket_id"] = ticket_id
            return update

        return agent_node

    # ---------------- escalation node (makes the ticket)
    def escalation_node(state: SupportState, config: RunnableConfig):
        if state.get("route") == "escalation":  # entry point 1: the router
            decision = state.get("decision") or {}
            kwargs = {
                "source": "router",
                "category": decision.get("source", "model"),
                "reason": decision.get("reason", ""),
                "issue_type": "router_escalation",
                "details": {"router_confidence": decision.get("confidence")},
            }
        else:  # entry point 2: an agent failed without making a ticket
            payload = state.get("escalation") or {}
            details = payload.get("details") or {}
            kwargs = {
                "source": "agent",
                "category": "agent_failure",
                "reason": f"Agent {state.get('route')} could not finish: "
                          f"{details.get('error') or details.get('reason') or 'unknown'}",
                "issue_type": payload.get("issue_type", "agent_failure"),
                "details": details,
            }
        try:
            result = escalation_agent.run(
                state["query"],
                history=state.get("messages", []),
                order_id=state.get("order_id"),
                thread_id=_thread_id(config),
                **kwargs,
            )
        except Exception:  # even the ticket could not be made: do not loop, just apologise
            logger.exception("escalation failed")
            return {"reply": FALLBACK_REPLY, "escalation": None, "ticket_id": None}
        ticket = result["escalation"]
        update = {"reply": result["reply"], "escalation": ticket, "ticket_id": ticket["ticket_id"]}
        if result.get("order_id"):
            update["order_id"] = result["order_id"]
        return update
    
    # ---------------- output guard node (after an agent, before finalize)
    def output_guard_node(state: SupportState):
        reply = state.get("reply", "")
        try:
            results = guard.output_check(reply)
            blocking = _blocking(results)
        except Exception:  # fail closed: do not send a reply nobody could check
            logger.exception("output guard crashed, holding the reply back")
            results = []
            blocking = [None]
            described = [{"risk_level": 3, "reason": "output guard unavailable"}]
        else:
            described = _describe(results)
        guard_state = {"input": state.get("guard", {}).get("input", []), "output": described}
        if not blocking:
            return {"guard": guard_state}
        logger.warning("output blocked: %s", described)
        ticket = state.get("escalation") or {}
        if ticket.get("ticket_id"):  # the agent already made a ticket: reuse it, make no second one
            try:
                update_ticket(
                    ticket["ticket_id"],
                    guard_blocked_reply=reply[:500],
                    guard_reasons=described,
                )
            except Exception:
                logger.exception("could not add guard details to ticket %s", ticket["ticket_id"])
            return {"guard": guard_state, "reply": ticket_reply(ticket["ticket_id"])}
        # no ticket yet: the escalation node makes one (it overwrites the reply)
        return {"guard": guard_state, "output_blocked": True}
    
    # ---------------- finalize node (bookkeeping, then END)
    def finalize_node(state: SupportState, config: RunnableConfig):
        ticket_id = (state.get("escalation") or {}).get("ticket_id")
        if ticket_id:  # tickets made by a tool do not know the message or the thread yet
            try:
                update_ticket(
                    ticket_id,
                    customer_message=state["query"],
                    thread_id=_thread_id(config),
                    recent_messages=format_recent_messages(state.get("messages", [])),
                )
            except Exception:
                logger.exception("could not add context to ticket %s", ticket_id)
        return {
            "messages": [HumanMessage(content=state["query"]), AIMessage(content=state["reply"])]
        }
        
    def after_input_guard(state: SupportState):
        return END if state["route"] == "blocked" else "router"

    def after_output_guard(state: SupportState):
        return "escalation" if state.get("output_blocked") else "finalize"


    def after_router(state: SupportState):
        return state["route"]
  
    def after_agent(state: SupportState):
        payload = state.get("escalation")
        return "escalation" if payload and not payload.get("ticket_id") else "output_guard"

    graph = StateGraph(SupportState)
    graph.add_node("input_guard", input_guard_node)
    graph.add_node("router", router_node)
    for name, agent in agents.items():
        graph.add_node(name, make_agent_node(name, agent))
    graph.add_node("output_guard", output_guard_node)
    graph.add_node("escalation", escalation_node)
    graph.add_node("finalize", finalize_node)

    
    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges(
        "input_guard", after_input_guard, {"router": "router", END: END}
    )
    graph.add_conditional_edges(
        "router", after_router, {n: n for n in AGENT_NAMES + ["escalation"]}
    )
    for name in AGENT_NAMES:
        graph.add_conditional_edges(
            name, after_agent, {"escalation": "escalation", "output_guard": "output_guard"}
        )
    graph.add_conditional_edges(
        "output_guard", after_output_guard, {"escalation": "escalation", "finalize": "finalize"}
    )
    graph.add_edge("escalation", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver())


class SupportSystem:
    """Thin wrapper: ask(message, thread_id) -> reply. One thread_id = one customer conversation."""

    def __init__(self, **parts):
        self.graph = build_graph(**parts)

    def run(self, message: str, thread_id: str = "default") -> dict:
        """Run one message and return the whole final state. One call = one trace."""
        with trace_request("support-chat", session_id=thread_id, input=message) as trace:
            state = self.graph.invoke(
                {"query": message},
                config={"configurable": {"thread_id": thread_id}, "callbacks": trace.callbacks},
            )
            _record_outcome(trace, state)
            return state

    def ask(self, message: str, thread_id: str = "default") -> str:
        return self.run(message, thread_id)["reply"]
    
    def history(self, thread_id: str) -> list[BaseMessage]:
        """Finished turns of one conversation (customer text and replies). Empty if unknown."""
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        return list((snapshot.values or {}).get("messages", []))




if __name__ == "__main__":
    system = SupportSystem()
    print("Support chat. Type 'quit' to stop.")
    while True:
        text = input("You: ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        if text:
            print("Agent:", system.ask(text, thread_id="cli"))