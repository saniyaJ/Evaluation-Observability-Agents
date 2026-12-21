"""Find the traces where the agent made too many tool calls.

A tool call is one tool step in the trace (track_order, report_wrong_product, report_broken_product,
report_missing_item). Ticket creation is not counted. A trace is kept when it has MORE than --max-calls tool
calls (default 2). For every kept trace it shows the trace id, the thread id, what the customer said, the reply,
the number of tool calls, and each tool call in order with its input and output.

    python analysis_too_many_tool_calls.py --hours 24
    python analysis_too_many_tool_calls.py --from 2026-12-01 --to 2026-12-08 --max-calls 3 --top 50 --save
    python analysis_too_many_tool_calls.py --trace-id <trace id> --hours 72      (look at one trace, kept or not)

Needs LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL (see connect_traces.py).
The output holds customer text, so treat a saved file as private.
"""
import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from connect_traces import LangfuseError, ObservationQuery, fail, fetch_observations

MAX_CALLS = 2
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def parse_day(text):
    """'2026-12-01' or '2026-12-01T08:30:00' as UTC."""
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a date: {text!r} (use 2026-12-01 or 2026-12-01T08:30:00)")
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    window = p.add_argument_group("dates (pick --hours, or --from with an optional --to)")
    window.add_argument("--hours", type=float, help="look back this many hours from now (default 24)")
    window.add_argument("--from", dest="from_time", type=parse_day, help="start, UTC")
    window.add_argument("--to", dest="to_time", type=parse_day, help="end, UTC (default: now)")
    p.add_argument("--max-calls", type=int, default=MAX_CALLS,
                   help=f"keep traces with MORE than this many tool calls (default {MAX_CALLS})")
    p.add_argument("--trace-id", default=None, help="look at this one trace only, whatever its number of tool calls")
    p.add_argument("--max-rows", type=int, default=2000, help="most tool steps to download (default 2000)")
    p.add_argument("--page-size", type=int, default=100, help="rows per request, 1-1000 (default 100)")
    p.add_argument("--environment", default=None, help="only this Langfuse environment")
    p.add_argument("--top", type=int, default=20,
                   help="show at most this many traces, most tool calls first (default 20; each one costs one extra request)")
    p.add_argument("--save", action="store_true", help="also write the result to output/too_many_tool_calls_<time>.json")
    return p


def resolve_window(args, now):
    if args.hours is not None and args.from_time is not None:
        fail("Use either --hours or --from, not both.")
    if args.from_time is not None:
        return args.from_time, args.to_time or now
    hours = 24 if args.hours is None else args.hours
    if hours <= 0:
        fail("--hours must be positive.")
    return now - timedelta(hours=hours), now


def run(args, now=None, http_get=None):
    """Fetch, analyse, return the result as a dict. Printing is done elsewhere."""
    now = now or datetime.now(timezone.utc)
    start, end = resolve_window(args, now)

    # 1) every tool step in the window (of one trace, if --trace-id is given), with its input and output text
    tools = fetch_observations(ObservationQuery(
        from_time=start, to_time=end, max_rows=args.max_rows, page_size=args.page_size,
        fields=("basic", "io"), type="TOOL", trace_id=args.trace_id, environment=args.environment), http_get)

    # 2) group the tool steps by trace
    traces = {}
    for row in tools.rows:
        if not row.get("traceId"):
            continue
        trace = traces.setdefault(row["traceId"], {
            "trace_id": row["traceId"], "thread_id": row.get("sessionId"), "started": row.get("startTime"),
            "customer_message": None, "reply": None, "tool_call_count": 0, "over_limit": False, "tool_calls": []})
        trace["tool_calls"].append({"tool": row.get("name"), "time": row.get("startTime"),
                                    "tool_input": row.get("input"), "tool_output": row.get("output")})
        if row.get("startTime") and (trace["started"] is None or row["startTime"] < trace["started"]):
            trace["started"] = row["startTime"]

    # 3) keep the traces with too many calls (with --trace-id, the one trace asked for), most calls first
    hits = []
    for trace in traces.values():
        trace["tool_call_count"] = len(trace["tool_calls"])
        trace["over_limit"] = trace["tool_call_count"] > args.max_calls
        if trace["over_limit"] or args.trace_id:
            hits.append(trace)
    hits.sort(key=lambda t: t["started"] or "", reverse=True)          # newest first ...
    hits.sort(key=lambda t: -t["tool_call_count"])                      # ... then most calls first (ties stay newest first)
    shown = hits[:args.top]

    # 4) for each trace shown, its top-level step: what the customer said and what the reply was
    for trace in shown:
        trace["tool_calls"].sort(key=lambda c: c["time"] or "")
        roots = fetch_observations(ObservationQuery(
            from_time=start - timedelta(hours=1),        # the top-level step starts a little before its tool steps
            to_time=end, max_rows=1, fields=("basic", "io"), trace_id=trace["trace_id"], is_root=True), http_get)
        if roots.rows:
            trace["customer_message"] = roots.rows[0].get("input")
            trace["reply"] = roots.rows[0].get("output")
            trace["thread_id"] = trace["thread_id"] or roots.rows[0].get("sessionId")

    return {
        "window": {"from": start.isoformat(), "to": end.isoformat()},
        "max_calls": args.max_calls,
        "tool_steps_downloaded": len(tools.rows),
        "truncated": tools.truncated,
        "traces_with_tool_calls": len(traces),
        "traces_over_limit": sum(t["over_limit"] for t in traces.values()),
        "traces": shown,
    }


def render(result):
    lines = [f"Window: {result['window']['from']}  to  {result['window']['to']}",
             f"Tool steps downloaded: {result['tool_steps_downloaded']}   "
             f"traces with tool calls: {result['traces_with_tool_calls']}   "
             f"traces with more than {result['max_calls']} calls: {result['traces_over_limit']} "
             f"({len(result['traces'])} shown)"]
    if result["truncated"]:
        lines.append("WARNING: --max-rows stopped the download early, so a trace at the edge may show fewer tool calls "
                     "than it made, and some traces may be missing. Raise --max-rows or narrow the dates.")
    for trace in result["traces"]:
        flag = "OVER the limit" if trace["over_limit"] else "within the limit"
        lines += ["", "=" * 70, f"trace_id  : {trace['trace_id']}", f"thread_id : {trace['thread_id']}",
                  f"started   : {trace['started']}", f"tool calls: {trace['tool_call_count']} ({flag})",
                  f"customer  : {trace['customer_message']}", f"reply     : {trace['reply']}"]
        for number, call in enumerate(trace["tool_calls"], start=1):
            lines += [f"  -- {number}. {call['tool']}  at {call['time']}",
                      f"     tool input : {call['tool_input']}",
                      f"     tool output: {call['tool_output']}"]
    return "\n".join(lines)


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        result = run(args)
    except LangfuseError:
        sys.exit(1)               # the problem was already logged where it was found
    print(render(result))
    if args.save:
        OUTPUT_DIR.mkdir(exist_ok=True)
        path = OUTPUT_DIR / f"too_many_tool_calls_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved to {path}")


if __name__ == "__main__":
    main()
