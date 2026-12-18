"""Shared setup for all tests.

Layout:  CustomerTriageAgent/agents/  (the code)   CustomerTriageAgent/tests/  (this folder)

Nothing here calls a real API unless a test is marked `live` AND you opt in.
"""
import os
from pathlib import Path
import sys 
import json 
import tempfile
import pytest
from langchain_core.messages import AIMessage 
# Tracing is OFF for every test. This must come before any agent module is imported, because
# the agents call load_dotenv() on import (which would pull your real Langfuse keys from .env).
# These are assigned, not setdefault, so a real value exported in your shell cannot switch tracing on.
# The keys are dummies: they stop Langfuse printing "no keys" warnings and mean the real keys are
# never loaded in tests (load_dotenv does not overwrite a value that is already set).
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-test-not-real"
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-test-not-real"


AGENTS_DIR =  Path(__file__).resolve().parent.parent / "agents"
sys.path.insert(0, str(AGENTS_DIR))

# orderDetails.py opens "logs/dataloader_*.log" relative to the CURRENT folder the moment it is
# imported, so run from a throw-away folder that has a logs/ directory.
_WORK = Path(tempfile.mkdtemp(prefix="agent-tests-"))
(_WORK / "logs").mkdir()
os.chdir(_WORK)

# A dummy key lets ChatOpenAI be constructed offline. A real key already in the environment is kept.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-real")

LIVE_ENABLED = os.environ.get("RUN_LIVE_TESTS") == "1" and not os.environ["OPENAI_API_KEY"].startswith("sk-test")
 
#If there is no live , so we are skipping live test to automatically run
def pytest_collection_modifyitems(config, items):
    if LIVE_ENABLED:
        return
    skip = pytest.mark.skip(reason="live test: set RUN_LIVE_TESTS=1 and a real OPENAI_API_KEY to run")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
            
# ----------------------------------------------------------------------------- test data
ORDERS = [
    {   # two products, 3899 cents
        "order_id": "ORD-10001", "customer_id": "CUST-1", "order_date": "2026-10-02T14:35:00+00:00",
        "products": [
            {"product_id": "SKU-A", "product_name": "Black Cotton T-Shirt (M)", "quantity": 2, "unit_price_cents": 1500},
            {"product_id": "SKU-B", "product_name": "Cotton Socks 3-Pack", "quantity": 1, "unit_price_cents": 899},
        ],
        "amount_paid_cents": 3899, "currency": "USD", "expected_delivery_date": "2026-10-09",
    },
    {   # placed, but no delivery events recorded
        "order_id": "ORD-10002", "customer_id": "CUST-2", "order_date": "2026-10-11T09:12:00+00:00",
        "products": [{"product_id": "SKU-C", "product_name": "Steel Water Bottle", "quantity": 1, "unit_price_cents": 2500}],
        "amount_paid_cents": 2500, "currency": "USD", "expected_delivery_date": "2026-10-18",
    },
    {   # three delivery events, stored out of order
        "order_id": "ORD-10003", "customer_id": "CUST-3", "order_date": "2026-09-20T10:00:00+00:00",
        "products": [{"product_id": "SKU-D", "product_name": "Desk Lamp", "quantity": 1, "unit_price_cents": 4200}],
        "amount_paid_cents": 4200, "currency": "USD", "expected_delivery_date": "2026-09-27",
    },
]
 
DELIVERIES = [
   {"order_id": "ORD-10001", "reached_location": "Columbus hub", "reached_date": "2026-10-03T15:10:00-04:00",
               "next_destination": "Chicago station", "expected_delivery_date": "2026-10-09", "status": "Transit"},
   {"order_id": "ORD-10003", "reached_location": "Austin, TX (delivered to front door)", "reached_date": "2026-09-26T16:00:00-05:00",
               "next_destination": None, "expected_delivery_date": "2026-09-27", "status": "Delivered"},
   {"order_id": "ORD-10003", "reached_location": "Dallas hub", "reached_date": "2026-09-23T08:00:00-05:00",
               "next_destination": "Austin local station", "expected_delivery_date": "2026-09-27", "status": "Transit"},
    {"order_id": "ORD-10003", "reached_location": "Austin local station", "reached_date": "2026-09-25T07:30:00-05:00",
                "next_destination": "Austin, TX", "expected_delivery_date": "2026-09-27", "status": "Out for delivery"},
    
]

@pytest.fixture
def od(tmp_path, monkeypatch):
    """The orderDetails module, pointed at a small known data folder (never your real data)."""
    import orderDetails
    (tmp_path / orderDetails.ORDER_FILE).write_text(json.dumps(ORDERS))
    (tmp_path / orderDetails.DELIVERY_FILE).write_text(json.dumps(DELIVERIES))
    monkeypatch.setattr(orderDetails, "DATA_DIR", tmp_path)
    return orderDetails

# ----------------------------------------------------------------------------- the fake model
class FakeLLM:
    """Stands in for the chat model. Plays back `script` one reply per call and records every
    message list it was sent. Calling it more often than the script allows fails the test."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []          # one entry per call: the list of messages the agent sent
        self.configs = []        # one entry per call: the config the agent passed (None if none)

    def invoke(self, messages, config=None):
        self.calls.append(list(messages))
        self.configs.append(config)      # what the agent passed as config (callbacks etc.)
        if not self.script:
            raise AssertionError(f"model called {len(self.calls)} times but the script only had "
                                 f"{len(self.calls) - 1} replies (the loop made an unexpected extra call)")
        return self.script.pop(0)
    
    
def tool_call(name, args, call_id="call_1"):
    """A model reply that asks for one tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def tool_calls(*calls):
    """A model reply that asks for several tools at once: (name, args, id) tuples."""
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": i} for n, a, i in calls])


def say(text):
    """A plain final answer (no tools)."""
    return AIMessage(content=text)


@pytest.fixture
def make_agent(od):
    """make_agent([replies]) -> (agent, fake). The agent is built normally (so __init__ runs) and
    only its model is swapped for the fake."""
    def _make(script):
        agent = od.FetchOrderAgent()
        fake = FakeLLM(script)
        agent.llm = fake
        return agent, fake
    return _make


# ----------------------------------------------------------------------------- deliveryIssue fixtures
@pytest.fixture
def di(tmp_path, monkeypatch):
    """The deliveryIssue module pointed at the small known data folder. Tickets the tools create are
    written to tickets.json in that same temporary folder (never your real data/tickets.json)."""
    import agents.deliveryIssue as deliveryIssue
    import escalationHuman
    (tmp_path / deliveryIssue.ORDERS_FILE).write_text(json.dumps(ORDERS))
    (tmp_path / deliveryIssue.DELIVERY_FILE).write_text(json.dumps(DELIVERIES))
    monkeypatch.setattr(deliveryIssue, "DATA_DIR", tmp_path)
    monkeypatch.setattr(escalationHuman, "DATA_DIR", tmp_path)   # create_ticket reads its own DATA_DIR
    return deliveryIssue


@pytest.fixture
def read_tickets(tmp_path):
    """read_tickets() -> the list of tickets saved so far (empty if none)."""
    def _read():
        path = tmp_path / "tickets.json"
        return json.loads(path.read_text()) if path.exists() else []
    return _read


@pytest.fixture
def make_delivery_agent(di):
    """make_delivery_agent([replies]) -> (agent, fake): a real DeliveryIssueAgent with only its model faked."""
    def _make(script):
        agent = di.DeliveryIssueAgent()
        fake = FakeLLM(script)
        agent.llm = fake
        return agent, fake
    return _make


# ------------------------------------------------------------------ fake Haiku client
class _Block:
    def __init__(self, text): self.text = text


class _Reply:
    def __init__(self, text): self.content = [_Block(text)]


class _Messages:
    def __init__(self, outer): self.outer = outer

    def create(self, **kwargs):
        self.outer.calls.append(kwargs)
        item = self.outer.replies.pop(0) if self.outer.replies else self.outer.default
        if isinstance(item, Exception):
            raise item
        return _Reply(item)


class FakeAnthropic:
    """Stands in for anthropic.Anthropic(). `replies` is a list of texts (or exceptions), used in order."""
    def __init__(self, replies=None, default='{"risk_level": 0, "reason": "ok"}'):
        self.replies, self.default, self.calls = list(replies or []), default, []
        self.messages = _Messages(self)


@pytest.fixture
def gmod():
    from guardrail import guard  # agents/guardrail/guard.py
    return guard


@pytest.fixture
def make_guard(gmod, monkeypatch):
    """make_guard(replies=[...]) -> (Guard, fake_client). The fake never touches the network."""
    def build(replies=None, default='{"risk_level": 0, "reason": "ok"}'):
        fake = FakeAnthropic(replies, default)
        monkeypatch.setattr(gmod.anthropic, "Anthropic", lambda *a, **k: fake)
        return gmod.Guard(), fake
    return build


@pytest.fixture
def no_llm(make_guard, monkeypatch):
    """A Guard whose LLM layers are switched off, so only the regex layers are under test."""
    g, fake = make_guard()
    monkeypatch.setattr(g, "_llm_harness", lambda text: (True, 0, "skipped"))
    monkeypatch.setattr(g, "_check_content_policy", lambda text: (True, ""))
    return g




# ----------------------------------------------------------------------------- helpers for live tests
class Spy:
    """Sits in front of the REAL model, passes every call through, and remembers what was sent."""

    def __init__(self, real, sent):
        self.real, self.sent = real, sent

    def invoke(self, messages):
        self.sent.append(list(messages))
        return self.real.invoke(messages)


def tools_used(messages):
    """Names of the tools the model asked for, found in the AI messages of a message list."""
    return [c["name"] for m in messages if getattr(m, "tool_calls", None) for c in m.tool_calls]


@pytest.fixture
def traced(od):
    """(order agent, sent): REAL model; `sent` records the messages of every model call."""
    agent = od.FetchOrderAgent()
    sent = []
    agent.llm = Spy(agent.llm, sent)
    return agent, sent


@pytest.fixture
def traced_delivery(di):
    """(delivery agent, sent): REAL model; `sent` records the messages of every model call."""
    agent = di.DeliveryIssueAgent()
    sent = []
    agent.llm = Spy(agent.llm, sent)
    return agent, sent
