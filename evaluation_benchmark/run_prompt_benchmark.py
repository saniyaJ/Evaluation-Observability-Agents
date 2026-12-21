"""Compares system prompts for the order details agent: same model, same test cases, one prompt per run.
For models x prompts together use run_grid_benchmark.py.

Needs the dataset made by run_benchmark.py (run `python evaluation/run_benchmark.py --upload-only` once).
Run from the project root:
    python evaluation/run_prompt_benchmark.py --limit 4          # smoke test
    python evaluation/run_prompt_benchmark.py                    # 60 test cases x 5 prompts
    python evaluation/run_prompt_benchmark.py --model gpt-5.4-nano --prompts baseline,short --save

Add or change prompts in PROMPTS below. 'baseline' is your current FetchOrder_system_prompt.
The scores are the same as in run_benchmark.py. Each run shows in Langfuse as 'prompt-<name>-<time>'.
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime

from langfuse import get_client

import run_benchmark as rb
from benchmark_data import DELIVERY_FILE, ORDERS_FILE

orderDetails = rb.orderDetails
logger = logging.getLogger(__name__)

BASELINE = orderDetails.FetchOrder_system_prompt

PROMPTS = {
    "baseline": BASELINE,
    "short": """You are the Order Details agent for an online store.
Use fetch_order_details for the order contents and payment, and fetch_delivery_info for tracking.
Use the order id given in the message exactly. Amounts are in cents: show them as dollars and cents with the currency.
If asked about a problem, payment or cancellation, say you can only help with order details and tracking here.
Keep replies short.""",
    "complete": BASELINE + """

Always call both tools for every order question, then reply with all of this, every time:
- order date, each product with its quantity and unit price, total paid with currency
- status in plain words, current location, next stop, the earlier stops in order, and the expected delivery date
If there are no tracking updates, say so and still give the order contents and the expected delivery date.""",
    "checklist": BASELINE + """

Before you answer, check the tool results and make sure the reply states every value the customer could need
for their question, copied exactly as the tool returned it: names, places, dates and amounts.
Never use a value that is not in the tool results.""",
    "fewshot": BASELINE + """

Example of a good tracking reply:
"Your order ORD-12345 is in transit. Latest: Dallas, TX hub on October 3, 2026, heading to Austin, TX local delivery station.
Earlier stops: Columbus, OH sorting facility. Expected delivery: October 9, 2026."
Example of a good details reply:
"Order ORD-12345, placed October 2, 2026: 2 x Black Cotton T-Shirt (M) at 15.00 USD each and 1 x Cotton Socks 3-Pack at 8.99 USD.
Total paid: 38.99 USD. Expected delivery: October 9, 2026." """,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="gpt-5.4-mini", help="one OpenAI model id for every prompt")
    parser.add_argument("--prompts", default=",".join(PROMPTS), help="comma separated names from PROMPTS")
    parser.add_argument("--reasoning", default="none", choices=rb.REASONING_CHOICES)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--dataset", default=rb.DATASET_NAME)
    parser.add_argument("--limit", type=int, help="only the first N test cases (smoke test)")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--save", action="store_true", help="write output/prompt_benchmark_<time>.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    missing = [n for n in ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL", "OPENAI_API_KEY"]
               if not os.environ.get(n, "").strip()]
    if missing:
        rb.fail("Set " + ", ".join(missing) + ".")
    names = [n.strip() for n in args.prompts.split(",") if n.strip()]
    unknown = [n for n in names if n not in PROMPTS]
    if unknown:
        rb.fail(f"Unknown prompt(s): {', '.join(unknown)}. Choose from: {', '.join(PROMPTS)}.")

    orderDetails.DATA_DIR = ORDERS_FILE.parent
    orderDetails.ORDER_FILE = ORDERS_FILE.name
    orderDetails.DELIVERY_FILE = DELIVERY_FILE.name
    orderDetails.TOOL_MAP = {name: rb.RecordedTool(tool) for name, tool in orderDetails.TOOL_MAP.items()}

    langfuse = get_client()
    items = langfuse.get_dataset(args.dataset).items
    if not items:
        rb.fail(f"Dataset '{args.dataset}' has no items. Run run_benchmark.py --upload-only first.")
    if args.limit:
        items = items[:args.limit]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summaries = []
    task = rb.make_task(rb.build_agent(args.model, args.reasoning, args.max_tokens), args.model)
    for name in names:
        logger.info("Running prompt '%s' on %d test cases (%s)...", name, len(items), args.model)
        orderDetails.FetchOrder_system_prompt = PROMPTS[name]  # the agent reads this when it builds each request
        result = langfuse.run_experiment(
            name="orderdetails-prompt-benchmark", run_name=f"prompt-{name}-{stamp}",
            description=f"prompt={name}, model={args.model}, reasoning={args.reasoning}",
            data=items, task=task, evaluators=[rb.score_item], run_evaluators=[rb.average_scores],
            max_concurrency=args.concurrency,
            metadata={"prompt": name, "model": args.model, "reasoning": args.reasoning})
        summary = {"prompt": name}
        for run_score in result.run_evaluations:
            summary[run_score.name.removeprefix("avg_")] = run_score.value
        summary["failed"] = [{"id": r.item.id, "scores": {e.name: e.value for e in r.evaluations if e.value < 1},
                              "reply": r.output["reply"]}
                             for r in result.item_results if any(e.value < 1 for e in r.evaluations)]
        summaries.append(summary)
    orderDetails.FetchOrder_system_prompt = BASELINE
    langfuse.flush()

    header = f"{'prompt':<14}" + "".join(f"{m:>16}" for m in rb.METRICS) + f"{'seconds':>10}{'$/1k asks':>11}"
    print("\n" + header + "\n" + "-" * len(header))
    for s in summaries:
        print(f"{s['prompt']:<14}" + "".join(f"{s[m]:>16.3f}" for m in rb.METRICS)
              + f"{s['seconds']:>10.2f}{s['cost_usd'] * 1000:>11.2f}")
    print("\nTokens and cost per prompt: Langfuse > Datasets > " + args.dataset + " > Runs")

    if args.save:
        out = rb.HERE / "output"
        out.mkdir(exist_ok=True)
        path = out / f"prompt_benchmark_{stamp}.json"
        path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        logger.info("Saved %s", path)


if __name__ == "__main__":
    try:
        main()
    except rb.BenchmarkError:
        sys.exit(1)
