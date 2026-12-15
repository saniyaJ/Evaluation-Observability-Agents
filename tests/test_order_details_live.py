"""LIVE tests: these call the real OpenAI API (small cost). Skipped unless you run, for example:

    RUN_LIVE_TESTS=1 OPENAI_API_KEY=sk-... pytest tests/live -v

They check what a fake model cannot: that the real model picks the right tool and uses the result.
The assertions are deliberately loose, because a real model's wording changes between runs.
They use the small known data set from conftest.py, never your real data.
"""
import pytest

from conftest import tools_used

pytestmark = pytest.mark.live


def test_where_is_my_order_uses_the_delivery_tool_and_mentions_the_location(traced):
    agent, sent = traced
    r = agent.run("Where is my order ORD-10003?")
    assert "fetch_delivery_info" in tools_used(sent[-1])
    assert "austin" in r["reply"].lower()
    assert r["escalation"] is None


def test_amounts_are_shown_in_dollars_not_cents(traced):
    agent, _ = traced
    r = agent.run("How much did I pay for ORD-10001?")
    assert "38.99" in r["reply"] and "3899" not in r["reply"]


def test_unknown_order_is_reported_without_inventing_details(traced):
    agent, _ = traced
    r = agent.run("Status of ORD-99999?")
    assert r["escalation"] is None
    assert any(w in r["reply"].lower() for w in ("not find", "no order", "couldn't find", "double-check", "unable"))


def test_a_cancellation_request_is_declined_as_out_of_scope(traced):
    agent, _ = traced
    r = agent.run("Please cancel ORD-10001")
    assert "cancel" in r["reply"].lower() or "only" in r["reply"].lower()
