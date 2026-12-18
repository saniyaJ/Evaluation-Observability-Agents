"""Tests for agents/deliveryIssue.py. No real API calls: the model is a scripted fake (conftest.py).

Data (conftest.py):
  ORD-10001  Black Cotton T-Shirt (M) x2, Cotton Socks 3-Pack x1    tracking: Transit (Columbus hub)
  ORD-10002  Steel Water Bottle                                     tracking: none
  ORD-10003  Desk Lamp                                              tracking: Delivered (Austin) - events stored out of order
"""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from conftest import say, tool_call, tool_calls


def run_tool(tool, **args):
    """Invoke a tool and parse its JSON answer."""
    return json.loads(tool.invoke(args))


# =============================================================================== A. extract_order_id
@pytest.mark.parametrize("text, expected", [
    ("ORD-12345", "ORD-12345"), ("ord 12345", "ORD-12345"), ("ORD_12345", "ORD-12345"), ("12345", "ORD-12345"),
    ("where is ORD-12345?", "ORD-12345"), ("no id", None), ("123", None), (None, None), (12345, None),
])
def test_extract_order_id(di, text, expected):
    assert di.extract_order_id(text) == expected


@pytest.mark.parametrize("text", [
    "ORD-12345", "ord 12345", "ORD12345", "ORD_12345", "12345", "ORD-", "", "I paid 99999 for ORD-12345",
    "ORD-11111 and ORD-22222", None, 5,
])
def test_the_copy_in_deliveryIssue_behaves_like_the_one_in_orderDetails(di, od, text):
    # extract_order_id is copied into several files; this fails if the copies ever drift apart.
    assert di.extract_order_id(text) == od.extract_order_id(text)


# =============================================================================== B. product matching
def test_tokens_lowercases_splits_and_drops_stopwords(di):
    assert di._tokens("The Black T-Shirt, size M") == ["black", "t", "shirt", "m"]


def test_tokens_of_nothing_meaningful_is_empty(di):
    assert di._tokens("a the of") == [] and di._tokens("") == []


@pytest.mark.parametrize("word, name, expected", [
    ("shirt", ["black", "cotton", "t", "shirt"], True),       # exact
    ("tshirt", ["t", "shirt"], True),                         # close enough (ratio >= 0.8)
    ("sock", ["cotton", "socks"], True),
    ("hoodie", ["t", "shirt"], False),
    ("lamp", ["steel", "water", "bottle"], False),
])
def test_word_in_name(di, word, name, expected):
    assert di._word_in_name(word, name) is expected


PRODUCTS = [
    {"product_id": "SKU-A", "product_name": "Black Cotton T-Shirt (M)", "quantity": 2},
    {"product_id": "SKU-B", "product_name": "Cotton Socks 3-Pack", "quantity": 1},
]


@pytest.mark.parametrize("said, expected_id", [
    ("black t-shirt", "SKU-A"), ("BLACK T-SHIRT", "SKU-A"), ("tshirt", "SKU-A"), ("cotton t-shirt", "SKU-A"),
    ("socks", "SKU-B"), ("cotton socks", "SKU-B"), ("sock", "SKU-B"), ("3 pack socks", "SKU-B"),
])
def test_match_finds_the_ordered_product(di, said, expected_id):
    assert di._match_ordered_item(said, PRODUCTS)["product_id"] == expected_id


@pytest.mark.parametrize("said", ["blue hoodie", "black hoodie", "red socks", "laptop", "", "the", "   "])
def test_match_returns_none_when_something_is_not_in_the_order(di, said):
    assert di._match_ordered_item(said, PRODUCTS) is None


def test_match_needs_every_word_to_match(di):
    assert di._match_ordered_item("black socks", PRODUCTS) is None   # 'black' is only on the t-shirt


def test_match_prefers_the_closest_sized_name(di):
    products = [{"product_id": "LONG", "product_name": "Cotton Socks Premium Gift Box"},
                {"product_id": "SHORT", "product_name": "Cotton Socks"}]
    assert di._match_ordered_item("cotton socks", products)["product_id"] == "SHORT"


def test_match_with_no_products(di):
    assert di._match_ordered_item("socks", []) is None


# =============================================================================== C. data helpers
def test_latest_event_is_the_newest_by_date_not_by_position_in_the_file(di):
    assert di._latest_event("ORD-10003")["status"] == "Delivered"   # stored first, but not last by date


def test_latest_event_is_case_insensitive_and_none_when_missing(di):
    assert di._latest_event("ord-10001")["reached_location"] == "Columbus hub"
    assert di._latest_event("ORD-10002") is None


def test_get_verified_order_success(di):
    order, problem = di._get_verified_order("ORD-10001")
    assert problem is None and order["order_id"] == "ORD-10001"


def test_get_verified_order_accepts_other_spellings_and_sentences(di):
    assert di._get_verified_order("ord 10001")[0]["order_id"] == "ORD-10001"
    assert di._get_verified_order("my order is ORD-10001 thanks")[0]["order_id"] == "ORD-10001"


def test_get_verified_order_bad_format(di):
    assert di._get_verified_order("hello") == (None, {"error": di.ORDER_ID_ERROR})
    assert di._get_verified_order(None) == (None, {"error": di.ORDER_ID_ERROR})


def test_get_verified_order_unknown_order(di):
    order, problem = di._get_verified_order("ORD-99999")
    assert order is None and "ORD-99999" in problem["error"]


def test_tracking_status(di):
    assert di._tracking_status("ORD-10001") == "Transit"
    assert di._tracking_status("ORD-10003") == "Delivered"
    assert di._tracking_status("ORD-10002") == "No tracking updates yet"


@pytest.mark.parametrize("items", [None, [], "socks", [""], ["  "], ["socks", ""], ["socks", 5], [None], 5])
def test_check_items_rejects_bad_lists(di, items):
    assert "required" in di._check_items(items, "broken_items")["error"]


def test_check_items_accepts_a_good_list(di):
    assert di._check_items(["socks"], "x") is None and di._check_items(["a", "b"], "x") is None


# =============================================================================== D. track_order
def test_track_order_in_transit(di):
    out = run_tool(di.track_order, order_id="ORD-10001")
    assert out["status"] == "in transit" and out["next_destination"] == "Chicago station"
    assert out["expected_delivery_date"] == "2026-10-09"
    assert "delivered_location" not in out


def test_track_order_delivered_gives_the_location_and_date(di):
    out = run_tool(di.track_order, order_id="ORD-10003")
    assert out["status"] == "delivered"
    assert out["delivered_location"] == "Austin, TX (delivered to front door)"
    assert out["delivered_date"].startswith("2026-09-26")
    assert "next_destination" not in out and "expected_delivery_date" not in out


def test_track_order_no_tracking_updates_yet(di):
    out = run_tool(di.track_order, order_id="ORD-10002")
    assert out["status"] == "no tracking updates yet" and out["expected_delivery_date"] == "2026-10-18"
    assert "may not have shipped" in out["message"]


def test_track_order_out_for_delivery_text(di, tmp_path):
    rows = json.loads((tmp_path / di.DELIVERY_FILE).read_text())
    rows.append({"order_id": "ORD-10001", "reached_location": "Chicago station", "reached_date": "2026-10-08T07:00:00-05:00",
                 "next_destination": "Your address", "expected_delivery_date": "2026-10-09", "status": "Out for delivery"})
    (tmp_path / di.DELIVERY_FILE).write_text(json.dumps(rows))
    assert run_tool(di.track_order, order_id="ORD-10001")["status"] == "out for delivery"


def test_track_order_unknown_status_passes_through_unchanged(di, tmp_path):
    rows = json.loads((tmp_path / di.DELIVERY_FILE).read_text())
    rows[0]["status"] = "Held at customs"
    (tmp_path / di.DELIVERY_FILE).write_text(json.dumps(rows))
    assert run_tool(di.track_order, order_id="ORD-10001")["status"] == "Held at customs"


def test_track_order_errors(di):
    assert run_tool(di.track_order, order_id="nope") == {"error": di.ORDER_ID_ERROR}
    assert "No order found" in run_tool(di.track_order, order_id="ORD-99999")["error"]


def test_track_order_never_creates_a_ticket(di, read_tickets):
    run_tool(di.track_order, order_id="ORD-10001")
    assert read_tickets() == []


# =============================================================================== E. report_wrong_product
def test_wrong_product_that_is_not_in_the_order_escalates(di, read_tickets):
    out = run_tool(di.report_wrong_product, order_id="ORD-10001", received_items=["blue hoodie"])
    assert out["wrong_product"] is True and out["escalated"] is True
    assert out["unexpected_items"] == ["blue hoodie"]
    assert out["ordered_items"] == ["Black Cotton T-Shirt (M)", "Cotton Socks 3-Pack"]
    assert out["handoff"]["ticket_id"] == "TKT-10001" and out["handoff"]["issue_type"] == "wrong_product"
    assert len(read_tickets()) == 1


def test_wrong_product_ticket_contents(di, read_tickets):
    run_tool(di.report_wrong_product, order_id="ORD-10001", received_items=["blue hoodie"])
    t = read_tickets()[0]
    assert t["order_id"] == "ORD-10001" and t["issue_type"] == "wrong_product"
    assert t["source"] == "agent" and t["category"] == "tool_escalation" and t["status"] == "open"
    assert t["details"] == {
        "ordered_items": ["Black Cotton T-Shirt (M)", "Cotton Socks 3-Pack"],
        "received_items": ["blue hoodie"], "unexpected_items": ["blue hoodie"], "delivery_status": "Transit"}


def test_wrong_product_that_matches_the_order_does_not_escalate(di, read_tickets):
    out = run_tool(di.report_wrong_product, order_id="ORD-10001", received_items=["black t-shirt"])
    assert out["wrong_product"] is False and out["escalated"] is False and "handoff" not in out
    assert read_tickets() == []


def test_wrong_product_one_good_one_bad_escalates_only_the_bad(di):
    out = run_tool(di.report_wrong_product, order_id="ORD-10001", received_items=["socks", "blue hoodie"])
    assert out["escalated"] is True and out["unexpected_items"] == ["blue hoodie"]


def test_wrong_product_delivery_status_is_context_not_a_blocker(di):
    out = run_tool(di.report_wrong_product, order_id="ORD-10003", received_items=["toaster"])
    assert out["escalated"] is True and out["handoff"]["details"]["delivery_status"] == "Delivered"
    out = run_tool(di.report_wrong_product, order_id="ORD-10002", received_items=["toaster"])
    assert out["handoff"]["details"]["delivery_status"] == "No tracking updates yet"


@pytest.mark.parametrize("bad_id", ["nope", "ORD-99999"])
def test_wrong_product_bad_order_creates_no_ticket(di, read_tickets, bad_id):
    out = run_tool(di.report_wrong_product, order_id=bad_id, received_items=["hoodie"])
    assert "error" in out and read_tickets() == []


@pytest.mark.parametrize("items", [[], [""], ["  "]])
def test_wrong_product_bad_item_list_creates_no_ticket(di, read_tickets, items):
    out = run_tool(di.report_wrong_product, order_id="ORD-10001", received_items=items)
    assert "received_items is required" in out["error"] and read_tickets() == []


def test_wrong_product_a_plain_string_instead_of_a_list_is_rejected_by_the_tool_schema(di):
    with pytest.raises(Exception):
        di.report_wrong_product.invoke({"order_id": "ORD-10001", "received_items": "blue hoodie"})


def test_each_escalation_makes_its_own_ticket_with_the_next_number(di, read_tickets):
    a = run_tool(di.report_wrong_product, order_id="ORD-10001", received_items=["hoodie"])
    b = run_tool(di.report_wrong_product, order_id="ORD-10003", received_items=["toaster"])
    assert [a["handoff"]["ticket_id"], b["handoff"]["ticket_id"]] == ["TKT-10001", "TKT-10002"]
    assert len(read_tickets()) == 2


# =============================================================================== F. broken and missing tools
ITEM_TOOLS = [("report_broken_product", "broken_items", "broken_product"),
              ("report_missing_item", "missing_items", "missing_item")]


@pytest.fixture(params=ITEM_TOOLS, ids=["broken", "missing"])
def item_tool(request, di):
    name, arg, issue = request.param
    return getattr(di, name), arg, issue


def test_item_in_the_order_escalates(item_tool, di, read_tickets):
    tool, arg, issue = item_tool
    out = run_tool(tool, order_id="ORD-10001", **{arg: ["cotton socks"]})
    assert out["escalated"] is True and out["not_in_order"] == []
    assert out["verified_items"] == [{"customer_said": "cotton socks", "product_id": "SKU-B",
                                      "product_name": "Cotton Socks 3-Pack", "ordered_quantity": 1}]
    assert out["handoff"]["issue_type"] == issue
    t = read_tickets()[0]
    assert t["issue_type"] == issue and t["details"]["delivery_status"] == "Transit"
    assert t["details"]["verified_items"][0]["product_id"] == "SKU-B"


def test_item_not_in_the_order_does_not_escalate_and_lists_what_was_ordered(item_tool, read_tickets):
    tool, arg, _ = item_tool
    out = run_tool(tool, order_id="ORD-10001", **{arg: ["blue hoodie"]})
    assert out["escalated"] is False and "handoff" not in out
    assert out["verified_items"] == [] and out["not_in_order"] == ["blue hoodie"]
    assert out["ordered_items"] == ["Black Cotton T-Shirt (M)", "Cotton Socks 3-Pack"]
    assert "None of the products" in out["message"] and read_tickets() == []


def test_item_one_in_order_one_not_escalates_with_both_lists(item_tool):
    tool, arg, _ = item_tool
    out = run_tool(tool, order_id="ORD-10001", **{arg: ["socks", "blue hoodie"]})
    assert out["escalated"] is True
    assert [v["product_id"] for v in out["verified_items"]] == ["SKU-B"] and out["not_in_order"] == ["blue hoodie"]
    assert out["handoff"]["details"]["not_in_order"] == ["blue hoodie"]


def test_item_two_phrases_for_the_same_product_are_counted_once(item_tool, read_tickets):
    tool, arg, _ = item_tool
    out = run_tool(tool, order_id="ORD-10001", **{arg: ["socks", "cotton socks"]})
    assert len(out["verified_items"]) == 1 and len(read_tickets()) == 1


def test_item_two_different_products_are_both_verified(item_tool):
    tool, arg, _ = item_tool
    out = run_tool(tool, order_id="ORD-10001", **{arg: ["t-shirt", "socks"]})
    assert sorted(v["product_id"] for v in out["verified_items"]) == ["SKU-A", "SKU-B"]
    assert out["verified_items"][0]["ordered_quantity"] in (1, 2)


def test_item_errors_create_no_ticket(item_tool, read_tickets):
    tool, arg, _ = item_tool
    assert run_tool(tool, order_id="nope", **{arg: ["socks"]}) == {"error": "A valid order id (for example ORD-48213) is required"}
    assert "No order found" in run_tool(tool, order_id="ORD-99999", **{arg: ["socks"]})["error"]
    assert f"{arg} is required" in run_tool(tool, order_id="ORD-10001", **{arg: []})["error"]
    assert f"{arg} is required" in run_tool(tool, order_id="ORD-10001", **{arg: [""]})["error"]
    assert read_tickets() == []


def test_item_issue_works_for_an_order_that_has_no_tracking_yet(item_tool):
    tool, arg, _ = item_tool
    out = run_tool(tool, order_id="ORD-10002", **{arg: ["water bottle"]})
    assert out["escalated"] is True and out["handoff"]["details"]["delivery_status"] == "No tracking updates yet"


# =============================================================================== G. escalate_to_human and _pick_handoff
def test_escalate_to_human_builds_the_ticket_and_the_payload(di, read_tickets):
    payload = di.escalate_to_human("ORD-10001", "wrong_product", {"x": 1})
    assert payload == {"handoff_to": "human_agent", "ticket_id": "TKT-10001", "order_id": "ORD-10001",
                       "issue_type": "wrong_product", "details": {"x": 1}}
    t = read_tickets()[0]
    assert t["reason"] == "wrong_product reported through the delivery tools" and t["details"] == {"x": 1}


def test_pick_handoff_returns_the_payload_only_when_escalated(di):
    handoff = {"ticket_id": "TKT-1"}
    assert di._pick_handoff(json.dumps({"escalated": True, "handoff": handoff})) == handoff
    assert di._pick_handoff(json.dumps({"escalated": False, "handoff": handoff})) is None
    assert di._pick_handoff(json.dumps({"escalated": True})) is None
    assert di._pick_handoff(json.dumps({"error": "x"})) is None


@pytest.mark.parametrize("raw", ["not json", "", None, json.dumps([1, 2]), json.dumps("text"), json.dumps(None)])
def test_pick_handoff_survives_garbage(di, raw):
    assert di._pick_handoff(raw) is None


# =============================================================================== H. the agent loop
def test_agent_builds_with_all_four_tools_bound(di):
    agent = di.DeliveryIssueAgent()
    names = sorted(t["function"]["name"] for t in agent.llm.kwargs["tools"])
    assert names == ["report_broken_product", "report_missing_item", "report_wrong_product", "track_order"]


def test_tool_map_matches_tools(di):
    assert set(di.TOOL_MAP) == {t.name for t in di.TOOLS}


def test_the_prompt_mentions_every_tool(di):
    for t in di.TOOLS:
        assert t.name in di.DELIVERY_ISSUE_SYSTEM_PROMPT   # a renamed tool must be renamed in the prompt too


def test_no_order_id_asks_for_it_without_calling_the_model(make_delivery_agent, di):
    agent, fake = make_delivery_agent([])
    assert agent.run("my parcel never came") == {"reply": di.ASK_ORDER_ID, "order_id": None, "escalation": None}
    assert fake.calls == []


def test_remembered_order_id_is_used_and_a_message_id_wins(make_delivery_agent):
    agent, fake = make_delivery_agent([say("a"), say("b")])
    assert agent.run("where is it?", order_id="ORD-10001")["order_id"] == "ORD-10001"
    assert agent.run("and ORD-10003?", order_id="ORD-10001")["order_id"] == "ORD-10003"
    assert "Order Id: ORD-10003" in fake.calls[1][-1].content


def test_direct_answer_one_call(make_delivery_agent):
    agent, fake = make_delivery_agent([say("Which product was it?")])
    r = agent.run("my item is broken ORD-10001")
    assert r == {"reply": "Which product was it?", "order_id": "ORD-10001", "escalation": None} and len(fake.calls) == 1


def test_first_call_has_system_prompt_history_then_customer_message(make_delivery_agent, di):
    agent, fake = make_delivery_agent([say("ok")])
    hist = [HumanMessage(content="hi"), AIMessage(content="hello")]
    agent.run("ORD-10001 is late", history=hist)
    msgs = fake.calls[0]
    assert isinstance(msgs[0], SystemMessage) and msgs[0].content == di.DELIVERY_ISSUE_SYSTEM_PROMPT
    assert msgs[1:3] == hist and "ORD-10001 is late" in msgs[-1].content


def test_only_the_last_ten_history_messages_are_sent(make_delivery_agent, di):
    agent, fake = make_delivery_agent([say("ok")])
    agent.run("ORD-10001", history=[HumanMessage(content=f"m{i}") for i in range(30)])
    assert [m.content for m in fake.calls[0][1:-1]] == [f"m{i}" for i in range(30 - di.MAX_HISTORY, 30)]


def test_tracking_round_feeds_the_result_back_and_does_not_escalate(make_delivery_agent, read_tickets):
    agent, fake = make_delivery_agent([tool_call("track_order", {"order_id": "ORD-10003"}, "t1"), say("It was delivered in Austin.")])
    r = agent.run("where is ORD-10003")
    assert r == {"reply": "It was delivered in Austin.", "order_id": "ORD-10003", "escalation": None}
    tm = fake.calls[1][-1]
    assert isinstance(tm, ToolMessage) and tm.tool_call_id == "t1" and json.loads(tm.content)["status"] == "delivered"
    assert read_tickets() == []


# ---- escalation through the loop
def test_escalation_returns_the_handoff_with_the_ticket_id(make_delivery_agent, read_tickets):
    agent, _ = make_delivery_agent([
        tool_call("report_wrong_product", {"order_id": "ORD-10001", "received_items": ["blue hoodie"]}, "w"),
        say("I have passed your case to our support team. Your ticket ID is TKT-10001.")])
    r = agent.run("I got a blue hoodie, ORD-10001")
    assert r["escalation"]["ticket_id"] == "TKT-10001" and r["escalation"]["issue_type"] == "wrong_product"
    assert len(read_tickets()) == 1


def test_ticket_id_is_added_when_the_model_forgets_it(make_delivery_agent):
    agent, _ = make_delivery_agent([
        tool_call("report_broken_product", {"order_id": "ORD-10001", "broken_items": ["socks"]}, "b"),
        say("I have passed this to a human agent.")])
    r = agent.run("my socks are broken ORD-10001")
    assert r["reply"] == "I have passed this to a human agent.\n\nYour ticket ID is TKT-10001."


def test_ticket_id_is_not_added_twice_when_the_model_already_said_it(make_delivery_agent):
    agent, _ = make_delivery_agent([
        tool_call("report_missing_item", {"order_id": "ORD-10001", "missing_items": ["socks"]}, "m"),
        say("Done. Ticket TKT-10001 is open.")])
    r = agent.run("socks missing ORD-10001")
    assert r["reply"] == "Done. Ticket TKT-10001 is open." and r["reply"].count("TKT-10001") == 1


def test_no_escalation_means_the_reply_is_untouched(make_delivery_agent):
    agent, _ = make_delivery_agent([
        tool_call("report_wrong_product", {"order_id": "ORD-10001", "received_items": ["black t-shirt"]}, "w"),
        say("That matches your order. What looks wrong?")])
    r = agent.run("wrong item ORD-10001")
    assert r["escalation"] is None and "ticket" not in r["reply"].lower()


def test_a_later_tool_error_does_not_erase_the_escalation(make_delivery_agent, read_tickets):
    agent, _ = make_delivery_agent([
        tool_call("report_wrong_product", {"order_id": "ORD-10001", "received_items": ["hoodie"]}, "w"),
        tool_call("nonexistent_tool", {}, "x"),
        say("Passed on.")])
    r = agent.run("ORD-10001 wrong item")
    assert r["escalation"]["ticket_id"] == "TKT-10001" and "TKT-10001" in r["reply"] and len(read_tickets()) == 1


def test_known_behaviour_two_escalating_rounds_make_two_tickets_and_the_last_one_is_returned(make_delivery_agent, read_tickets):
    agent, _ = make_delivery_agent([
        tool_call("report_wrong_product", {"order_id": "ORD-10001", "received_items": ["hoodie"]}, "1"),
        tool_call("report_broken_product", {"order_id": "ORD-10001", "broken_items": ["socks"]}, "2"),
        say("Done.")])
    r = agent.run("ORD-10001")
    assert len(read_tickets()) == 2 and r["escalation"]["ticket_id"] == "TKT-10002"


def test_two_escalating_tools_in_one_round(make_delivery_agent, read_tickets):
    agent, _ = make_delivery_agent([
        tool_calls(("report_wrong_product", {"order_id": "ORD-10001", "received_items": ["hoodie"]}, "a"),
                   ("report_missing_item", {"order_id": "ORD-10001", "missing_items": ["socks"]}, "b")),
        say("Done.")])
    r = agent.run("ORD-10001")
    assert len(read_tickets()) == 2 and r["escalation"]["ticket_id"] == "TKT-10002"


# ---- bad tool use
def test_unknown_tool_is_reported_back(make_delivery_agent):
    agent, fake = make_delivery_agent([tool_call("refund_everything", {}, "z"), say("sorry")])
    assert agent.run("ORD-10001")["reply"] == "sorry"
    assert "unknown tool refund_everything" in json.loads(fake.calls[1][-1].content)["error"]


@pytest.mark.parametrize("name, args", [
    ("report_wrong_product", {"order_id": "ORD-10001", "received_items": "blue hoodie"}),   # string, not a list
    ("report_wrong_product", {"order_id": "ORD-10001"}),                                    # missing argument
    ("track_order", {"order_id": None}),
    ("track_order", {}),
])
def test_bad_tool_arguments_are_reported_back_and_make_no_ticket(make_delivery_agent, read_tickets, name, args):
    agent, fake = make_delivery_agent([tool_call(name, args, "q"), say("ok")])
    r = agent.run("ORD-10001")
    assert r["reply"] == "ok" and r["escalation"] is None and read_tickets() == []
    assert "Tool call failed" in json.loads(fake.calls[1][-1].content)["error"]


def test_tool_that_crashes_is_reported_back(make_delivery_agent, di, tmp_path):
    (tmp_path / di.ORDERS_FILE).unlink()
    agent, fake = make_delivery_agent([tool_call("track_order", {"order_id": "ORD-10001"}, "c"), say("could not check")])
    assert agent.run("ORD-10001")["reply"] == "could not check"
    assert "Tool call failed" in json.loads(fake.calls[1][-1].content)["error"]


# ---- the round limit
def test_round_limit_without_a_ticket_uses_the_fallback_failure_payload(make_delivery_agent, di):
    agent, fake = make_delivery_agent([tool_call("track_order", {"order_id": "ORD-10001"}, f"c{i}") for i in range(3)])
    r = agent.run("ORD-10001")
    assert len(fake.calls) == di.MAX_TOOL_ROUNDS == 3
    assert r["reply"] == di.FALLBACK
    assert r["escalation"] == {"handoff_to": "human_agent", "order_id": "ORD-10001", "issue_type": "agent_failure",
                               "details": {"reason": "tool loop limit reached"}}


def test_round_limit_with_an_existing_ticket_tells_the_customer_about_it(make_delivery_agent, read_tickets):
    import escalationHuman
    agent, fake = make_delivery_agent([
        tool_call("report_wrong_product", {"order_id": "ORD-10001", "received_items": ["hoodie"]}, "1"),
        tool_call("track_order", {"order_id": "ORD-10001"}, "2"),
        tool_call("track_order", {"order_id": "ORD-10001"}, "3")])
    r = agent.run("ORD-10001")
    assert len(fake.calls) == 3
    assert r["reply"] == escalationHuman.ticket_reply("TKT-10001")
    assert r["escalation"]["ticket_id"] == "TKT-10001" and len(read_tickets()) == 1


def test_answering_on_the_last_round_is_not_a_failure(make_delivery_agent):
    agent, _ = make_delivery_agent([tool_call("track_order", {"order_id": "ORD-10001"}, "1"),
                                    tool_call("track_order", {"order_id": "ORD-10001"}, "2"), say("in transit")])
    r = agent.run("ORD-10001")
    assert r["reply"] == "in transit" and r["escalation"] is None


@pytest.mark.parametrize("script, query", [
    ([say("a")], "ORD-10001"),
    ([], "no id"),
    ([tool_call("track_order", {"order_id": "ORD-10001"}, "1")] * 3, "ORD-10001"),
    ([tool_call("report_wrong_product", {"order_id": "ORD-10001", "received_items": ["hoodie"]}, "1"), say("x")], "ORD-10001"),
])
def test_every_path_returns_the_same_three_keys(make_delivery_agent, script, query):
    agent, _ = make_delivery_agent(script)
    assert set(agent.run(query)) == {"reply", "order_id", "escalation"}


def test_agent_is_stateless_between_runs(make_delivery_agent):
    agent, fake = make_delivery_agent([
        tool_call("report_wrong_product", {"order_id": "ORD-10001", "received_items": ["hoodie"]}, "1"), say("done"),
        say("tracking answer")])
    agent.run("ORD-10001 wrong item")
    r = agent.run("where is ORD-10003")
    assert r["escalation"] is None and r["reply"] == "tracking answer"   # the earlier ticket did not leak into this run
    assert len(fake.calls[2]) == 2 and "ORD-10003" in fake.calls[2][-1].content


def test_the_scripted_model_fails_loudly_on_an_unexpected_extra_call(make_delivery_agent):
    agent, _ = make_delivery_agent([])
    with pytest.raises(AssertionError, match="unexpected extra call"):
        agent.run("ORD-10001")


# =============================================================================== I. warnings from the tools
# A tool reports a problem by adding "warnings" to its JSON result (observability.make_warning records).
# The trace records the result as the tool returned it, so the warning shows on that tool's own step there.
# The agent loop removes it before the model sees the result. Nothing else collects or counts warnings.
# First warning: a broken / missing-item report where NONE of the products the customer named match the
# order. It is not escalated, so you can check: is the product really not in the order, or is the matching wrong?
ORDERED = ["Black Cotton T-Shirt (M)", "Cotton Socks 3-Pack"]       # ORD-10001, as in the data above
TOOLS_WITH_ITEMS = [("report_broken_product", "broken_items", "broken_product"),
                    ("report_missing_item", "missing_items", "missing_item")]
MODEL_VISIBLE_KEYS = {"order_id", "verified_items", "not_in_order", "escalated", "ordered_items", "message"}


def tool_json(di, tool_name, order_id="ORD-10001", **args):
    """A tool's raw result, parsed."""
    return json.loads(di.TOOL_MAP[tool_name].invoke({"order_id": order_id, **args}))


@pytest.mark.parametrize("tool_name, arg, issue_type", TOOLS_WITH_ITEMS)
def test_no_matching_item_returns_a_warning_with_what_the_customer_said(di, tool_name, arg, issue_type):
    data = tool_json(di, tool_name, **{arg: ["blue hoodie"]})
    assert data["escalated"] is False
    assert data["warnings"] == [{
        "code": "item_not_in_order",
        "message": "none of the item names matched the order",
        "detail": {
            "issue_type": issue_type,
            "ordered_items": ORDERED,
            "items": [{"customer_said": "blue hoodie", "words": ["blue", "hoodie"],
                       "found_in_no_product": ["blue", "hoodie"]}],
        },
    }]


def test_the_code_constant(di):
    assert di.ITEM_NOT_IN_ORDER == "item_not_in_order"


@pytest.mark.parametrize("said, words, found_nowhere", [
    ("broken piece", ["broken", "piece"], ["broken", "piece"]),   # the damage was passed, not a product
    ("blue hoodie", ["blue", "hoodie"], ["blue", "hoodie"]),      # genuinely not ordered
    ("black socks", ["black", "socks"], []),                      # each word exists, but not in ONE product name
    ("the", [], []),                                              # nothing meaningful to match
])
def test_the_warning_says_why_nothing_matched(di, said, words, found_nowhere):
    data = tool_json(di, "report_broken_product", broken_items=[said])
    assert data["warnings"][0]["detail"]["items"] == [
        {"customer_said": said, "words": words, "found_in_no_product": found_nowhere}]


def test_every_unmatched_text_is_listed_in_order(di):
    data = tool_json(di, "report_missing_item", missing_items=["blue hoodie", "red cap"])
    assert [i["customer_said"] for i in data["warnings"][0]["detail"]["items"]] == ["blue hoodie", "red cap"]


def test_the_warning_uses_the_products_of_that_order(di):
    data = tool_json(di, "report_broken_product", order_id="ORD-10002", broken_items=["black socks"])
    detail = data["warnings"][0]["detail"]
    assert detail["ordered_items"] == ["Steel Water Bottle"] and detail["items"][0]["found_in_no_product"] == ["black", "socks"]


def test_the_tool_result_only_adds_the_warnings_key(di):
    data = tool_json(di, "report_broken_product", broken_items=["blue hoodie"])
    assert set(data) == MODEL_VISIBLE_KEYS | {"warnings"}
    assert data["verified_items"] == [] and data["not_in_order"] == ["blue hoodie"]


# ---- results with NO warning
@pytest.mark.parametrize("tool_name, arg, issue_type", TOOLS_WITH_ITEMS)
@pytest.mark.parametrize("items", [["socks", "blue hoodie"], ["socks"]])     # some matched / all matched
def test_matching_items_give_no_warning(di, tool_name, arg, issue_type, items):
    assert "warnings" not in tool_json(di, tool_name, **{arg: items})


@pytest.mark.parametrize("tool_name, arg, issue_type", TOOLS_WITH_ITEMS)
def test_tool_errors_give_no_warning(di, tool_name, arg, issue_type):
    for bad in (dict(order_id="nope", **{arg: ["socks"]}), dict(order_id="ORD-99999", **{arg: ["socks"]}),
                dict(**{arg: []})):
        data = tool_json(di, tool_name, **bad)
        assert "error" in data and "warnings" not in data


@pytest.mark.parametrize("received", [["blue hoodie"], ["black t-shirt"]])
def test_a_wrong_product_report_gives_no_warning(di, received):
    # unmatched items are what a wrong-product complaint SHOULD show; matched ones are a different case
    assert "warnings" not in tool_json(di, "report_wrong_product", received_items=received)


def test_tracking_gives_no_warning(di):
    assert "warnings" not in tool_json(di, "track_order")


# ---- _without_warnings: what the model is handed
WARN = {"code": "c", "message": "m", "detail": {}}


def test_warnings_are_removed_and_everything_else_is_kept(di):
    clean = di._without_warnings(json.dumps({"status": "ok", "n": 1, "warnings": [WARN]}))
    assert json.loads(clean) == {"status": "ok", "n": 1}


@pytest.mark.parametrize("bad", [[], "text", 5, None, {"code": "x"}, [WARN, "junk"]])
def test_a_warnings_field_is_removed_whatever_it_holds(di, bad):
    assert json.loads(di._without_warnings(json.dumps({"a": 1, "warnings": bad}))) == {"a": 1}


def test_a_result_without_warnings_is_returned_untouched(di):
    raw = '{"a":   1}'                                   # odd spacing proves it is not re-written
    assert di._without_warnings(raw) is raw


@pytest.mark.parametrize("raw", [None, "", "not json", "[]", "5", "null", '"text"', "{}", '{"escalated": false}'])
def test_unreadable_or_unrelated_results_are_left_alone(di, raw):
    assert di._without_warnings(raw) is raw


# ---- through the agent loop
@pytest.mark.parametrize("tool_name, arg, issue_type", TOOLS_WITH_ITEMS)
def test_the_agent_still_answers_normally_when_a_warning_fires(make_delivery_agent, read_tickets, tool_name, arg, issue_type):
    agent, _ = make_delivery_agent([
        tool_call(tool_name, {"order_id": "ORD-10001", arg: ["blue hoodie"]}, "c"),
        say("Your order has a t-shirt and socks. Which one do you mean?")])
    r = agent.run("my hoodie is broken ORD-10001")
    assert r == {"reply": "Your order has a t-shirt and socks. Which one do you mean?",
                 "order_id": "ORD-10001", "escalation": None}
    assert read_tickets() == []                            # nothing was escalated


def test_the_model_does_not_see_the_warnings(make_delivery_agent):
    agent, fake = make_delivery_agent([
        tool_call("report_broken_product", {"order_id": "ORD-10001", "broken_items": ["blue hoodie"]}, "c"), say("ok")])
    agent.run("ORD-10001 hoodie broken")
    sent = fake.calls[1][-1].content                       # the tool message handed back to the model
    assert "warning" not in sent.lower() and "item_not_in_order" not in sent
    assert set(json.loads(sent)) == MODEL_VISIBLE_KEYS      # exactly what it saw before warnings existed


def test_the_model_still_sees_the_not_in_order_message(make_delivery_agent):
    agent, fake = make_delivery_agent([
        tool_call("report_broken_product", {"order_id": "ORD-10001", "broken_items": ["blue hoodie"]}, "c"), say("ok")])
    agent.run("ORD-10001 hoodie broken")
    assert "None of the products the customer named are in this order" in json.loads(fake.calls[1][-1].content)["message"]


def test_a_partial_match_still_escalates_and_the_model_sees_the_normal_result(make_delivery_agent, read_tickets):
    agent, fake = make_delivery_agent([
        tool_call("report_broken_product", {"order_id": "ORD-10001", "broken_items": ["socks", "blue hoodie"]}, "c"), say("ok")])
    r = agent.run("ORD-10001")
    assert r["escalation"]["ticket_id"] == "TKT-10001" and len(read_tickets()) == 1
    assert "warnings" not in json.loads(fake.calls[1][-1].content)


# ---- the point of the design: a NEW warning from ANY tool needs no change in the agent
class NewKindOfTool:
    """A made-up tool that reports a warning nobody has written code for."""
    def invoke(self, args):
        import observability
        return json.dumps({"status": "slow carrier", "warnings": [
            observability.make_warning("carrier_delay", "carrier is late", {"days": 9})]})


def test_a_brand_new_warning_from_any_tool_is_hidden_from_the_model(make_delivery_agent, di, monkeypatch):
    monkeypatch.setitem(di.TOOL_MAP, "track_order", NewKindOfTool())
    agent, fake = make_delivery_agent([tool_call("track_order", {"order_id": "ORD-10001"}, "t"), say("It is late.")])
    r = agent.run("where is ORD-10001")
    assert r["reply"] == "It is late."
    assert json.loads(fake.calls[1][-1].content) == {"status": "slow carrier"}
