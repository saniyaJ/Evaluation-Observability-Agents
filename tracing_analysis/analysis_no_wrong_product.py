"""Find the traces where a customer reported a wrong product, but what they named matches the order.

This is the "no_wrong_product" warning (NO_WRONG_PRODUCT in deliveryIssue.py), raised by the report_wrong_product tool.
For every trace it shows the trace id, the thread id, what the customer said, the reply, and for the tool
step that raised the warning: the tool input, the tool output and the warning details
(ordered_items = what the order contains, described_items = what the customer said they received).

    python analysis_no_wrong_product.py --hours 24
    python analysis_no_wrong_product.py --from 2026-12-01 --to 2026-12-08 --top 50 --save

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

WARNING_CODE = "no_wrong_product"
TOOL_NAME = "report_wrong_product"        # the only tool that raises this warning, so only its steps are downloaded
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
    p.add_argument("--max-rows", type=int, default=2000, help="most report_wrong_product steps to download (default 2000)")
    p.add_argument("--page-size", type=int, default=100, help="rows per request, 1-1000 (default 100)")
    p.add_argument("--environment", default=None, help="only this Langfuse environment")
    p.add_argument("--top", type=int, default=20,
                   help="show at most this many traces, newest first (default 20; each one costs one extra request)")
    p.add_argument("--save", action="store_true", help="also write the result to output/no_wrong_product_<time>.json")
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

    # 1) every report_wrong_product step in the window, with its input and output text
    tools = fetch_observations(ObservationQuery(
        from_time=start, to_time=end, max_rows=args.max_rows, page_size=args.page_size,
        fields=("basic", "io"), type="TOOL", name=TOOL_NAME, environment=args.environment), http_get)

    # 2) keep the steps whose output carries the warning, grouped by trace
    traces = {}
    for row in tools.rows:
        data = row.get("output")
        for _ in range(2):          # the output is a JSON string, sometimes a JSON string inside a JSON string
            if isinstance(data, str):
                try:
                    data = json.loads(data)
                except ValueError:
                    break
        found = data.get("warnings") if isinstance(data, dict) else None
        matching = [w for w in found if isinstance(w, dict) and w.get("code") == WARNING_CODE] if isinstance(found, list) else []
        if not matching or not row.get("traceId"):
            continue
        trace = traces.setdefault(row["traceId"], {
            "trace_id": row["traceId"], "thread_id": row.get("sessionId"), "started": row.get("startTime"),
            "customer_message": None, "reply": None, "tool_steps": []})
        trace["tool_steps"].append({"tool": row.get("name"), "time": row.get("startTime"),
                                    "tool_input": row.get("input"), "tool_output": row.get("output"),
                                    "warnings": matching})
        if row.get("startTime") and (trace["started"] is None or row["startTime"] < trace["started"]):
            trace["started"] = row["startTime"]

    hits = sorted(traces.values(), key=lambda t: t["started"] or "", reverse=True)
    shown = hits[:args.top]

    # 3) for each trace shown, its top-level step: what the customer said and what the reply was
    for trace in shown:
        trace["tool_steps"].sort(key=lambda s: s["time"] or "")
        roots = fetch_observations(ObservationQuery(
            from_time=start - timedelta(hours=1),        # the top-level step starts a little before its tool steps
            to_time=end, max_rows=1, fields=("basic", "io"), trace_id=trace["trace_id"], is_root=True), http_get)
        if roots.rows:
            trace["customer_message"] = roots.rows[0].get("input")
            trace["reply"] = roots.rows[0].get("output")
            trace["thread_id"] = trace["thread_id"] or roots.rows[0].get("sessionId")

    return {
        "window": {"from": start.isoformat(), "to": end.isoformat()},
        "code": WARNING_CODE,
        "tool_steps_downloaded": len(tools.rows),
        "truncated": tools.truncated,
        "traces_with_warning": len(hits),
        "traces": shown,
    }


def render(result):
    lines = [f"Window: {result['window']['from']}  to  {result['window']['to']}",
             f"Tool steps downloaded: {result['tool_steps_downloaded']}   "
             f"traces with warning '{result['code']}': {result['traces_with_warning']} ({len(result['traces'])} shown)"]
    if result["truncated"]:
        lines.append("WARNING: --max-rows stopped the download early, so some traces may be missing. "
                     "Raise --max-rows or narrow the dates.")
    for trace in result["traces"]:
        lines += ["", "=" * 70, f"trace_id : {trace['trace_id']}", f"thread_id: {trace['thread_id']}",
                  f"started  : {trace['started']}", f"customer : {trace['customer_message']}",
                  f"reply    : {trace['reply']}"]
        for step in trace["tool_steps"]:
            lines += [f"  -- tool {step['tool']}  at {step['time']}",
                      f"     tool input : {step['tool_input']}",
                      f"     tool output: {step['tool_output']}"]
            for warning in step["warnings"]:
                lines += [f"     warning    : {warning.get('code')} - {warning.get('message')}",
                          f"     details    : {json.dumps(warning.get('detail'))}"]
    return "\n".join(lines)


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        result = run(args)
    except Exception as e:
        print(f"Something went wrong: {e}")              
    print(render(result))
    if args.save:
        OUTPUT_DIR.mkdir(exist_ok=True)
        path = OUTPUT_DIR / f"no_wrong_product_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved to {path}")


if __name__ == "__main__":
    main()
