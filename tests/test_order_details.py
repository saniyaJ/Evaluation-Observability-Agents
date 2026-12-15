"""Tests for agents/orderDetails.py. No real API calls: the model is a scripted (conftest.py)."""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from conftest import say, tool_call, tool_calls

# ====================================== A. extract_order_id =========================================
@pytest.mark.parametrize("text",["ORD-12345","ORD 12345","ord-12345","ord 12345",
                                 "12345","ORD12345","ORD_12345", "Ord - 12345",
                                 "where is ORD-12345?", "my order (ORD-12345), please", "order number: 12345",
                                 ])
def test_extract_orderid_accepts_every_format(od,text):
    assert od.extract_order_id(text) == "ORD-12345"
    
@pytest.mark.parametrize("text", ["", "no id here", "order 123", "call 1234", "ORD-", "ORD", None, 12345, ["ORD-12345"], {}])
def test_extract_returns_none_when_there_is_no_id(od, text):
    assert od.extract_order_id(text) is None


def test_extract_prefers_the_ord_form_over_a_bare_number(od):
    assert od.extract_order_id("I paid 99999 cents for ORD-12345") == "ORD-12345"


def test_extract_uses_the_first_ord_id(od):
    assert od.extract_order_id("ORD-11111 or maybe ORD-22222") == "ORD-11111"


def test_extract_known_behaviour_a_bare_five_digit_number_is_read_as_an_order_id(od):
    # Documented limitation: "12345" in any sentence becomes an order id.
    assert od.extract_order_id("I was charged 38999 cents") == "ORD-38999"

#========================================= B1. loaders  ======================================
def test_load_order_json_is_keyed_by_upper_case_id_with_typed_fields(od):
    orders = od.load_order_json()
    assert set(orders) == {"ORD-10001", "ORD-10002", "ORD-10003"}
    o = orders["ORD-10001"]
    assert o.amount_paid_cents == 3899 and o.currency == "USD"
    assert [p.quantity for p in o.products] == [2, 1]
    assert o.expected_delivery_date.isoformat() == "2026-10-09"


def test_load_delivery_json_groups_events_per_order(od):
    d = od.load_delivery_json()
    assert len(d["ORD-10001"]) == 1 and len(d["ORD-10003"]) == 3
    assert "ORD-10002" not in d


def test_load_delivery_json_next_destination_defaults_to_none(od, tmp_path):
    record = {k: v for k, v in __import__("conftest").DELIVERIES[0].items() if k != "next_destination"}
    (tmp_path / od.DELIVERY_FILE).write_text(json.dumps([record]))
    assert od.load_delivery_json()["ORD-10001"][0].next_destination is None


def test_load_order_json_lowercase_ids_in_the_file_are_normalised(od, tmp_path):
    rec = dict(__import__("conftest").ORDERS[0], order_id="ord-10001")
    (tmp_path / od.ORDER_FILE).write_text(json.dumps([rec]))
    assert "ORD-10001" in od.load_order_json()


def test_load_order_json_missing_file_raises(od, tmp_path):
    (tmp_path / od.ORDER_FILE).unlink()
    with pytest.raises(FileNotFoundError):
        od.load_order_json()


def test_load_order_json_record_missing_a_field_raises(od, tmp_path):
    rec = {k: v for k, v in __import__("conftest").ORDERS[0].items() if k != "amount_paid_cents"}
    (tmp_path / od.ORDER_FILE).write_text(json.dumps([rec]))
    with pytest.raises(Exception):
        od.load_order_json()
        
#================================================= B2. fetch_order_details ==============================
def test_order_details_found(od):
    out = json.loads(od.fetch_order_details.invoke({"order_id": "ORD-10001"}))
    assert out["order_id"] == "ORD-10001" and out["amount_paid_cents"] == 3899
    assert out["products"][0]["product_name"] == "Black Cotton T-Shirt (M)"
    assert "error" not in out


@pytest.mark.parametrize("given", ["ord 10001", "ORD_10001", "10001", "my order is ORD-10001 please"])
def test_order_details_normalises_the_id(od, given):
    assert json.loads(od.fetch_order_details.invoke({"order_id": given}))["order_id"] == "ORD-10001"


def test_order_details_unknown_order(od):
    out = json.loads(od.fetch_order_details.invoke({"order_id": "ORD-99999"}))
    assert "ORD-99999" in out["error"] and "No order found" in out["error"]


@pytest.mark.parametrize("bad", ["", "hello", "123"])
def test_order_details_bad_format_gives_the_valid_id_error(od, bad):
    assert json.loads(od.fetch_order_details.invoke({"order_id": bad})) == {"error": od.ORDER_ID_ERROR}


def test_order_details_output_is_valid_json_with_serialisable_dates(od):
    raw = od.fetch_order_details.invoke({"order_id": "ORD-10001"})
    assert isinstance(raw, str)
    out = json.loads(raw)
    assert out["order_date"].startswith("2026-10-02") and out["expected_delivery_date"] == "2026-10-09"


def test_order_details_rejects_none_before_running(od):
    with pytest.raises(Exception):  # LangChain's schema check refuses None for a str argument
        od.fetch_order_details.invoke({"order_id": None})


# =============================================================================== B3. fetch_delivery_info
def test_delivery_info_with_one_event(od):
    out = json.loads(od.fetch_delivery_info.invoke({"order_id": "ORD-10001"}))
    assert out["status"] == "Transit" and out["current_location"] == "Columbus hub"
    assert out["next_destination"] == "Chicago station" and len(out["history"]) == 1


def test_delivery_info_sorts_events_and_uses_the_latest(od):
    out = json.loads(od.fetch_delivery_info.invoke({"order_id": "ORD-10003"}))
    assert [e["reached_location"] for e in out["history"]] == [
        "Dallas hub", "Austin local station", "Austin, TX (delivered to front door)"]
    assert out["status"] == "Delivered"
    assert out["current_location"] == "Austin, TX (delivered to front door)"
    assert out["next_destination"] is None


def test_delivery_info_status_comes_from_the_record_not_a_default(od):
    out = json.loads(od.fetch_delivery_info.invoke({"order_id": "ORD-10003"}))
    assert out["status"] != "On the way"


def test_delivery_info_order_with_no_events(od):
    out = json.loads(od.fetch_delivery_info.invoke({"order_id": "ORD-10002"}))
    assert out["status"] == "No delivery events recorded yet"
    assert out["history"] == [] and out["expected_delivery_date"] == "2026-10-18"
    assert out["current_location"] == ""


def test_delivery_info_unknown_order(od):
    assert "No order found" in json.loads(od.fetch_delivery_info.invoke({"order_id": "ORD-99999"}))["error"]


def test_delivery_info_bad_format(od):
    assert json.loads(od.fetch_delivery_info.invoke({"order_id": "nope"})) == {"error": od.ORDER_ID_ERROR}


def test_delivery_info_event_for_an_order_that_does_not_exist_is_ignored(od, tmp_path):
    rows = __import__("conftest").DELIVERIES + [dict(__import__("conftest").DELIVERIES[0], order_id="ORD-77777")]
    (tmp_path / od.DELIVERY_FILE).write_text(json.dumps(rows))
    assert "No order found" in json.loads(od.fetch_delivery_info.invoke({"order_id": "ORD-77777"}))["error"]


# =============================================================================== C. the agent
def test_agent_builds_with_both_tools_bound(od):
    agent = od.FetchOrderAgent()
    names = [t["function"]["name"] for t in agent.llm.kwargs["tools"]]
    assert sorted(names) == ["fetch_delivery_info", "fetch_order_details"]


def test_tool_map_matches_tools(od):
    assert set(od.TOOL_MAP) == {t.name for t in od.TOOLS}


def test_no_order_id_anywhere_asks_for_it_and_never_calls_the_model(make_agent, od):
    agent, fake = make_agent([])
    r = agent.run("where is my order?")
    assert r == {"reply": od.ASK_ORDER_ID, "order_id": None, "escalation": None}
    assert fake.calls == []


def test_order_id_from_an_earlier_turn_is_used(make_agent):
    agent, fake = make_agent([say("ok")])
    r = agent.run("and when will it arrive?", order_id="ORD-10001")
    assert r["order_id"] == "ORD-10001"
    assert "Order Id: ORD-10001" in fake.calls[0][-1].content


def test_an_id_in_the_message_beats_the_remembered_id(make_agent):
    agent, fake = make_agent([say("ok")])
    r = agent.run("what about ORD-10003?", order_id="ORD-10001")
    assert r["order_id"] == "ORD-10003"
    assert "Order Id: ORD-10003" in fake.calls[0][-1].content


def test_direct_answer_needs_one_model_call(make_agent):
    agent, fake = make_agent([say("Your order is on its way.")])
    r = agent.run("status of ORD-10001")
    assert r == {"reply": "Your order is on its way.", "order_id": "ORD-10001", "escalation": None}
    assert len(fake.calls) == 1


def test_first_call_messages_are_system_then_history_then_the_customer(make_agent, od):
    agent, fake = make_agent([say("ok")])
    hist = [HumanMessage(content="hi"), AIMessage(content="hello")]
    agent.run("status of ORD-10001", history=hist)
    msgs = fake.calls[0]
    assert isinstance(msgs[0], SystemMessage) and msgs[0].content == od.FetchOrder_system_prompt
    assert msgs[1:3] == hist
    last = msgs[-1]
    assert isinstance(last, HumanMessage) and "ORD-10001" in last.content and "status of ORD-10001" in last.content


def test_only_the_last_ten_history_messages_are_sent(make_agent, od):
    agent, fake = make_agent([say("ok")])
    hist = [HumanMessage(content=f"m{i}") for i in range(25)]
    agent.run("status of ORD-10001", history=hist)
    sent = [m.content for m in fake.calls[0][1:-1]]
    assert sent == [f"m{i}" for i in range(25 - od.MAX_HISTORY, 25)]


def test_history_none_is_fine(make_agent):
    agent, fake = make_agent([say("ok")])
    agent.run("status of ORD-10001", history=None)
    assert len(fake.calls[0]) == 2  # system + customer


def test_one_tool_round_runs_the_tool_and_feeds_the_result_back(make_agent):
    agent, fake = make_agent([tool_call("fetch_delivery_info", {"order_id": "ORD-10003"}, "abc"), say("Delivered in Austin.")])
    r = agent.run("where is ORD-10003?")
    assert r["reply"] == "Delivered in Austin." and r["escalation"] is None
    assert len(fake.calls) == 2
    second = fake.calls[1]
    assert isinstance(second[-2], AIMessage) and second[-2].tool_calls[0]["id"] == "abc"
    tm = second[-1]
    assert isinstance(tm, ToolMessage) and tm.tool_call_id == "abc"
    assert json.loads(tm.content)["status"] == "Delivered"


def test_two_tools_in_one_round_both_run_and_both_results_go_back(make_agent):
    agent, fake = make_agent([
        tool_calls(("fetch_order_details", {"order_id": "ORD-10001"}, "t1"),
                   ("fetch_delivery_info", {"order_id": "ORD-10001"}, "t2")),
        say("done")])
    agent.run("everything about ORD-10001")
    tms = [m for m in fake.calls[1] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tms] == ["t1", "t2"]
    assert json.loads(tms[0].content)["amount_paid_cents"] == 3899
    assert json.loads(tms[1].content)["status"] == "Transit"


def test_two_sequential_rounds(make_agent):
    agent, fake = make_agent([
        tool_call("fetch_order_details", {"order_id": "ORD-10001"}, "a"),
        tool_call("fetch_delivery_info", {"order_id": "ORD-10001"}, "b"),
        say("final")])
    r = agent.run("ORD-10001 please")
    assert r["reply"] == "final" and len(fake.calls) == 3
    assert [m.tool_call_id for m in fake.calls[2] if isinstance(m, ToolMessage)] == ["a", "b"]


def test_unknown_tool_name_does_not_crash_and_reports_an_error(make_agent):
    agent, fake = make_agent([tool_call("delete_everything", {"x": 1}, "z"), say("sorry")])
    r = agent.run("ORD-10001")
    assert r["reply"] == "sorry" and r["escalation"] is None
    err = json.loads([m for m in fake.calls[1] if isinstance(m, ToolMessage)][0].content)["error"]
    assert "unknown tool" in err and "delete_everything" in err


def test_tool_that_raises_is_reported_back_and_the_loop_continues(make_agent, od, tmp_path):
    (tmp_path / od.ORDER_FILE).unlink()  # the tool will raise FileNotFoundError
    agent, fake = make_agent([tool_call("fetch_order_details", {"order_id": "ORD-10001"}, "q"), say("could not look it up")])
    r = agent.run("ORD-10001")
    assert r["reply"] == "could not look it up"
    assert "Tool call failed" in json.loads(fake.calls[1][-1].content)["error"]


def test_tool_called_with_bad_arguments_is_reported_back(make_agent):
    agent, fake = make_agent([tool_call("fetch_order_details", {"order_id": None}, "n"), say("ok")])
    r = agent.run("ORD-10001")
    assert r["reply"] == "ok"
    assert "Tool call failed" in json.loads(fake.calls[1][-1].content)["error"]


def test_tool_called_with_missing_arguments_is_reported_back(make_agent):
    agent, fake = make_agent([tool_call("fetch_order_details", {}, "m"), say("ok")])
    agent.run("ORD-10001")
    assert "Tool call failed" in json.loads(fake.calls[1][-1].content)["error"]


def test_tool_error_for_unknown_order_goes_back_as_normal_tool_output(make_agent):
    agent, fake = make_agent([tool_call("fetch_order_details", {"order_id": "ORD-99999"}, "u"), say("not found")])
    r = agent.run("ORD-10001")
    assert r["reply"] == "not found"
    assert "No order found" in json.loads(fake.calls[1][-1].content)["error"]


def test_round_limit_stops_after_three_calls_and_escalates(make_agent, od):
    script = [tool_call("fetch_order_details", {"order_id": "ORD-10001"}, f"c{i}") for i in range(3)]
    agent, fake = make_agent(script)
    r = agent.run("ORD-10001")
    assert len(fake.calls) == od.MAX_TOOL_ROUNDS == 3
    assert r["reply"] == od.FALLBACK and r["order_id"] == "ORD-10001"
    assert r["escalation"] == {"handoff_to": "human_agent", "order_id": "ORD-10001",
                               "issue_type": "agent_failure", "details": {"reason": "tool loop limit reached"}}
    assert "ticket_id" not in r["escalation"]  # the caller still has to create the ticket


def test_answer_on_the_last_allowed_round_is_not_an_escalation(make_agent):
    agent, fake = make_agent([tool_call("fetch_order_details", {"order_id": "ORD-10001"}, "1"),
                              tool_call("fetch_order_details", {"order_id": "ORD-10001"}, "2"),
                              say("made it")])
    r = agent.run("ORD-10001")
    assert r["reply"] == "made it" and r["escalation"] is None and len(fake.calls) == 3


@pytest.mark.parametrize("script, query", [
    ([say("a")], "ORD-10001"),
    ([], "no id"),
    ([tool_call("fetch_order_details", {"order_id": "ORD-10001"}, "1")] * 3, "ORD-10001"),
])
def test_every_path_returns_the_same_three_keys(make_agent, script, query):
    agent, _ = make_agent(script)
    r = agent.run(query)
    assert set(r) == {"reply", "order_id", "escalation"}
    assert isinstance(r["reply"], str) and (r["escalation"] is None or isinstance(r["escalation"], dict))


def test_agent_is_stateless_between_runs(make_agent):
    agent, fake = make_agent([say("one"), say("two")])
    agent.run("ORD-10001")
    agent.run("ORD-10003")
    assert "ORD-10001" not in fake.calls[1][-1].content and "ORD-10003" in fake.calls[1][-1].content
    assert len(fake.calls[1]) == 2  # nothing carried over from the first run


def test_the_scripted_model_really_fails_when_the_loop_over_calls(make_agent):
    # Guards the guard: an empty script must blow up on the first model call.
    agent, _ = make_agent([])
    with pytest.raises(AssertionError, match="unexpected extra call"):
        agent.run("ORD-10001")
