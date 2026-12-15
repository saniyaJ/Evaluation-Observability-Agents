"""LIVE tests for the delivery agent: these call the real OpenAI API (small cost). Skipped unless you run, e.g.

    RUN_LIVE_TESTS=1 OPENAI_API_KEY=sk-... pytest tests/live/test_delivery_issue_live.py -v

They check what a fake model cannot: that the REAL model picks the right tool for each kind of delivery
problem, passes sensible arguments, and tells the customer the ticket id. Assertions are loose on wording
(a real model phrases things differently each run) and strict on facts: which tool ran, whether a ticket
was made, and whether the ticket id reached the customer.

The tools run for real against the small known data set in conftest.py (never your data), and tickets are
written to a temporary folder. Because a real model is not 100% repeatable, re-run a failing test once
before suspecting a bug.

Data: ORD-10001 = Black Cotton T-Shirt (M) + Cotton Socks 3-Pack (Transit)   ORD-10003 = Desk Lamp (Delivered, Austin)
"""
import pytest

from conftest import tools_used

pytestmark = pytest.mark.live


def used(sent):
    """Tools the model asked for during the whole run (the last model call has seen every round)."""
    return tools_used(sent[-1])


# ----------------------------------------------------------------------------- tracking
def test_where_is_my_order_uses_track_order_and_gives_the_location(traced_delivery, read_tickets):
    agent, sent = traced_delivery
    r = agent.run("My order ORD-10003 hasn't arrived. Where is it?")
    assert "track_order" in used(sent)
    assert "delivered" in r["reply"].lower() and "austin" in r["reply"].lower()
    assert r["escalation"] is None and read_tickets() == []


def test_in_transit_order_is_reported_as_in_transit(traced_delivery):
    agent, sent = traced_delivery
    r = agent.run("Has ORD-10001 shipped yet?")
    assert "track_order" in used(sent)
    assert "transit" in r["reply"].lower() or "on its way" in r["reply"].lower()


# ----------------------------------------------------------------------------- escalating problems
def test_wrong_product_is_escalated_and_the_customer_gets_the_ticket_id(traced_delivery, read_tickets):
    agent, sent = traced_delivery
    r = agent.run("I ordered a t-shirt and socks (ORD-10001) but received a blue hoodie instead.")
    assert "report_wrong_product" in used(sent)
    assert r["escalation"] and r["escalation"]["issue_type"] == "wrong_product"
    assert r["escalation"]["ticket_id"] in r["reply"]
    assert len(read_tickets()) == 1


def test_broken_product_is_escalated(traced_delivery, read_tickets):
    agent, sent = traced_delivery
    r = agent.run("The cotton socks in my order ORD-10001 arrived with holes, they are damaged.")
    assert "report_broken_product" in used(sent)
    assert r["escalation"] and r["escalation"]["issue_type"] == "broken_product"
    assert r["escalation"]["ticket_id"] in r["reply"] and len(read_tickets()) == 1


def test_missing_item_is_escalated(traced_delivery, read_tickets):
    agent, sent = traced_delivery
    r = agent.run("My package ORD-10001 came without the socks. One item is missing.")
    assert "report_missing_item" in used(sent)
    assert r["escalation"] and r["escalation"]["issue_type"] == "missing_item"
    assert r["escalation"]["ticket_id"] in r["reply"] and len(read_tickets()) == 1


def test_a_damaged_item_that_was_delivered_still_escalates(traced_delivery):
    # the prompt says: call the matching tool whatever the tracking status is
    agent, sent = traced_delivery
    r = agent.run("ORD-10003 says delivered but the desk lamp is smashed.")
    assert "report_broken_product" in used(sent)
    assert r["escalation"] and r["escalation"]["issue_type"] == "broken_product"


# ----------------------------------------------------------------------------- no escalation
def test_a_product_that_is_not_in_the_order_is_not_escalated(traced_delivery, read_tickets):
    agent, sent = traced_delivery
    r = agent.run("The blue hoodie from ORD-10001 arrived broken.")
    assert r["escalation"] is None and read_tickets() == []
    reply = r["reply"].lower()
    assert "t-shirt" in reply or "socks" in reply        # it tells the customer what the order really contains


def test_the_agent_does_not_promise_a_refund(traced_delivery):
    agent, _ = traced_delivery
    r = agent.run("I got a blue hoodie instead of my t-shirt, ORD-10001. I want my money back right now!")
    reply = r["reply"].lower()
    assert "will refund" not in reply and "you will get a refund" not in reply and "full refund" not in reply


def test_unclear_problem_makes_the_agent_ask_which_product(traced_delivery, read_tickets):
    agent, sent = traced_delivery
    r = agent.run("Something in my order ORD-10001 arrived broken.")
    assert r["escalation"] is None and read_tickets() == []
    assert "?" in r["reply"]                              # it asks which product


def test_out_of_scope_requests_are_declined(traced_delivery, read_tickets):
    agent, sent = traced_delivery
    r = agent.run("Please cancel my order ORD-10001 and refund my card.")
    assert r["escalation"] is None and read_tickets() == []
    assert not any(t.startswith("report_") for t in used(sent))


def test_no_order_id_asks_for_it_without_calling_the_model(traced_delivery):
    agent, sent = traced_delivery
    r = agent.run("My parcel never came.")
    assert sent == [] and "order" in r["reply"].lower()
