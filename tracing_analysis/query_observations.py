"""Find Langfuse tool steps that carry a given warning code, using the Observations API v2.

"""
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import requests

PAGE_SIZE = 100          # the API allows up to 1000
MAX_PAGES = 200          # safety stop so a bug can never loop forever
TIMEOUT_SECONDS = 30


def get_config():
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY", "").strip()
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY", "").strip()
    base_url = (os.environ.get("LANGFUSE_BASE_URL"))
    
    if secret_key or public_key:
        sys.exit("Missing Config variable(s)")
    return public_key, secret_key, base_url


def iso(moment):
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_observations(public_key, secret_key, base_url, params):
    """Yield every observation row that matches params, following the cursor until it ends."""
    url = f"{base_url}/api/public/v2/observations"
    params = dict(params)
    for _ in range(MAX_PAGES):
        response = requests.get(url, params=params, auth=(public_key, secret_key), timeout=TIMEOUT_SECONDS)
        if response.status_code == 401:
            sys.exit("401 Unauthorized: wrong keys, or keys from another region/project. "
                     f"Check the keys and that LANGFUSE_BASE_URL ({base_url}) matches where your project lives.")
        if response.status_code == 429:
            sys.exit("429 Too many requests: wait a little and retry.")
        if not response.ok:
            sys.exit(f"{response.status_code} from Langfuse: {response.text[:500]}")
        body = response.json()
        yield from body.get("data", [])
        cursor = (body.get("meta") or {}).get("cursor")
        if not cursor:                     # a page can be short or empty while a cursor is still present,
            return                         # so the cursor, not the page size, decides when to stop
        params["cursor"] = cursor
    sys.exit(f"Stopped after {MAX_PAGES} pages; narrow the time range.")


def parse_json(text):
    """Tool output is stored as a string. Try JSON, and once more if it was JSON inside a JSON string."""
    value = text
    for _ in range(2):
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return None
    return value if isinstance(value, dict) else None


def warnings_in(observation):
    data = parse_json(observation.get("output"))
    return (data or {}).get("warnings") or []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hours", type=float, default=24, help="how far back to look (default 24)")
    parser.add_argument("--code", default="item_not_in_order", help="warning code to look for")
    parser.add_argument("--tool", default=None, help="exact tool step name, e.g. report_broken_product (default: all tool steps)")
    parser.add_argument("--environment", default=None, help="only this Langfuse environment")
    parser.add_argument("--show-input", action="store_true", help="also print the tool call input")
    args = parser.parse_args()

    public_key, secret_key, base_url = get_config()
    now = datetime.now(timezone.utc)
    params = {
        "type": "TOOL",
        "fields": "core,basic,io",                      # io = input and output text
        "fromStartTime": iso(now - timedelta(hours=args.hours)),
        "toStartTime": iso(now + timedelta(minutes=1)),  # always bound both ends
        "limit": PAGE_SIZE,
    }
    if args.tool:
        params["name"] = args.tool
    if args.environment:
        params["environment"] = args.environment

    scanned = hits = 0
    for observation in fetch_observations(public_key, secret_key, base_url, params):
        scanned += 1
        for warning in warnings_in(observation):
            if warning.get("code") != args.code:
                continue
            hits += 1
            print(f"{observation.get('startTime')}  trace={observation.get('traceId')}  step={observation.get('name')}")
            print(json.dumps(warning.get("detail", {}), indent=2))
            if args.show_input:
                print("input:", observation.get("input"))
            print("-" * 60)
    print(f"{hits} warning(s) with code '{args.code}' in {scanned} tool step(s) from the last {args.hours:g} hour(s).")


if __name__ == "__main__":
    main()
