"""Which traces used a lot of tokens?

Pure functions: rows in, results out. No network, no printing.
The rows are observations fetched with fields that include "usage" (and "basic" for the type).

A trace's tokens are the sum over its GENERATION observations (the model calls) only.
Spans and tool steps are skipped, so a parent that repeats its children's usage cannot count twice.
"""
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import argparse
import json
import sys
from pathlib import Path

from connect_traces import FIELD_GROUPS, ObservationQuery, fetch_observations

HIGH_TOKENS_LIMIT = 5000
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

@dataclass
class TraceUsage:
    trace_id: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    model_calls: int = 0
    first_start: str | None = None
    message: str | None = None          # the customer message, filled by attach_messages()
    calls: list = field(default_factory=list)   # (observation id, name, total tokens) of each model call

def _number(value):
    """A real number, or None. Strings, None and booleans do not count."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None

def observation_tokens(observation):
    """(input, output, total) tokens of one observation. Missing numbers become 0.

    Uses inputUsage/outputUsage/totalUsage, falling back to the usageDetails dict.
    A missing total is input + output.
    """
    details = observation.get("usageDetails") if isinstance(observation.get("usageDetails"), dict) else {}
    tokens_in = _number(observation.get("inputUsage"))
    tokens_out = _number(observation.get("outputUsage"))
    total = _number(observation.get("totalUsage"))
    if tokens_in is None:
        tokens_in = _number(details.get("input"))
    if tokens_out is None:
        tokens_out = _number(details.get("output"))
    if total is None:
        total = _number(details.get("total"))
    tokens_in, tokens_out = int(tokens_in or 0), int(tokens_out or 0)
    total = int(total) if total is not None else tokens_in + tokens_out
    return tokens_in, tokens_out, total

def summarize_traces(rows):
    """One TraceUsage per trace, from model-call rows. Rows of other types or without a traceId are ignored."""
    traces = {}
    for row in rows:
        trace_id = row.get("traceId")
        if not trace_id or row.get("type") != "GENERATION":
            continue
        usage = traces.setdefault(trace_id, TraceUsage(trace_id))
        tokens_in, tokens_out, total = observation_tokens(row)
        usage.input_tokens += tokens_in
        usage.output_tokens += tokens_out
        usage.total_tokens += total
        usage.cost += _number(row.get("totalCost")) or 0.0
        usage.model_calls += 1
        usage.calls.append((row.get("id"), row.get("name"), total))
        start = row.get("startTime")
        if start and (usage.first_start is None or start < usage.first_start):
            usage.first_start = start
    return list(traces.values())


def high_token_traces(traces, min_tokens=HIGH_TOKENS_LIMIT, top=None):
    """Traces with total tokens >= min_tokens, biggest first. top limits how many are returned."""
    picked = sorted((t for t in traces if t.total_tokens >= min_tokens),
                    key=lambda t: (-t.total_tokens, t.trace_id))
    return picked if top is None else picked[:top]

def attach_messages(traces, root_rows):
    """Fill in each trace's customer message from root observations fetched with the "io" field."""
    by_trace = {row.get("traceId"): row.get("input") for row in root_rows if row.get("traceId")}
    for usage in traces:
        message = by_trace.get(usage.trace_id)
        usage.message = message if isinstance(message, str) else None
    return traces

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
    p.add_argument("--max-rows", type=int, default=2000, help="most observations to download (default 2000)")
    p.add_argument("--page-size", type=int, default=100, help="rows per request, 1-1000 (default 100)")
    p.add_argument("--fields", default="core,basic,usage",
                   help=f"field groups to download, comma separated, from: {', '.join(FIELD_GROUPS)} "
                        "(this report needs basic and usage, and they are added if missing)")
    p.add_argument("--environment", default=None, help="only this Langfuse environment")
    p.add_argument("--min-tokens", type=int, default=HIGH_TOKENS_LIMIT,
                   help=f"a trace is 'high' at or above this many tokens (default {HIGH_TOKENS_LIMIT})")
    p.add_argument("--top", type=int, default=10, help="show at most this many traces (default 10)")
    p.add_argument("--with-messages", action="store_true",
                   help="also fetch each trace's customer message (one extra download, includes text)")
    p.add_argument("--save", action="store_true", help="also write the result to output/high_tokens_<time>.json")
    return p


def resolve_window(args, now):
    if args.hours is not None and args.from_time is not None:
        raise "Use either --hours or --from, not both."
    if args.from_time is not None:
        return args.from_time, args.to_time or now
    hours = 24 if args.hours is None else args.hours
    if hours <= 0:
        raise "--hours must be positive."
    return now - timedelta(hours=hours), now


def run(args,  now=None, http_get=None):
    """Fetch, analyse, return the result as a dict. Printing is done elsewhere."""
    now = now or datetime.now(timezone.utc)
    start, end = resolve_window(args, now)
    fields = tuple(dict.fromkeys(f.strip() for f in args.fields.split(",") if f.strip()))
    fields = tuple(dict.fromkeys(fields + ("basic", "usage")))
    fetch = (lambda q: fetch_observations( q, http_get)) if http_get else (lambda q: fetch_observations( q))

    fetched = fetch(ObservationQuery(
        from_time=start, to_time=end, max_rows=args.max_rows, page_size=args.page_size,
        fields=fields, type="GENERATION", environment=args.environment))
    traces = summarize_traces(fetched.rows)
    high = high_token_traces(traces, args.min_tokens, args.top)

    if args.with_messages and high:
        roots = fetch(ObservationQuery(
            from_time=start, to_time=end, max_rows=args.max_rows, page_size=args.page_size,
            fields=("basic", "io"), is_root=True, environment=args.environment))
        attach_messages(high, roots.rows)

    return {
        "window": {"from": start.isoformat(), "to": end.isoformat()},
        "min_tokens": args.min_tokens,
        "model_call_rows": len(fetched.rows),
        "truncated": fetched.truncated,
        "traces_seen": len(traces),
        "high_token_traces": [
            {"trace_id": t.trace_id, "total_tokens": t.total_tokens, "input_tokens": t.input_tokens,
             "output_tokens": t.output_tokens, "cost": round(t.cost, 6), "model_calls": t.model_calls,
             "first_start": t.first_start, "message": t.message}
            for t in high],
    }

def render(result):
    lines = [f"Window: {result['window']['from']}  to  {result['window']['to']}",
             f"Model calls downloaded: {result['model_call_rows']}   traces seen: {result['traces_seen']}"]
    if result["truncated"]:
        lines.append("WARNING: --max-rows stopped the download early. Traces at the edge may show fewer tokens "
                     "than they used. Raise --max-rows or narrow the dates.")
    high = result["high_token_traces"]
    lines.append(f"High-token traces (>= {result['min_tokens']} tokens): {len(high)} shown")
    for t in high:
        lines.append(f"  {t['total_tokens']:>8} tokens  (in {t['input_tokens']}, out {t['output_tokens']}, "
                     f"{t['model_calls']} calls, cost {t['cost']})  trace={t['trace_id']}  {t['first_start'] or ''}")
        if t["message"]:
            lines.append(f"            customer said: {t['message'][:120]!r}")
    return "\n".join(lines)


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        result = run(args)
    except Exception as e:
        print(f"Something went wrong: {e}")
    print(render(result))
    if args.save:
        OUTPUT_DIR.mkdir(exist_ok=True)
        path = OUTPUT_DIR / f"high_tokens_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved to {path}")


if __name__ == "__main__":
    main()
