"""Models x prompts grid for the order details agent, with cost and the Pareto front.
Same test cases for every cell, one Langfuse run per (model, prompt). The prompts are the ones in
run_prompt_benchmark.py (edit them there).

The scores are the same as in run_benchmark.py. Each run shows in Langfuse as 'grid-<model>-<name>-<time>'.

Needs the dataset made by run_benchmark.py (run `python evaluation/run_benchmark.py --upload-only` once).
Run from the project root:
    python evaluation/run_grid_benchmark.py --limit 4          # smoke test
    python evaluation/run_grid_benchmark.py                    # full grid: 3 models x 5 prompts x 60 test cases
    python evaluation/run_grid_benchmark.py --models gpt-5.4-nano --prompts baseline,short --save

"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime

from langfuse import get_client

import run_benchmark as rb
from run_prompt_benchmark import BASELINE, PROMPTS
from benchmark_data import DELIVERY_FILE, ORDERS_FILE

orderDetails = rb.orderDetails
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=rb.DEFAULT_MODELS, help="comma separated OpenAI model ids")
    parser.add_argument("--prompts", default=",".join(PROMPTS), help="comma separated names from PROMPTS")
    parser.add_argument("--reasoning", default="none", choices=rb.REASONING_CHOICES)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--dataset", default=rb.DATASET_NAME)
    parser.add_argument("--limit", type=int, help="only the first N test cases (smoke test)")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--save", action="store_true", help="write output/grid_benchmark_<time>.json")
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
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for model in models:
        task = rb.make_task(rb.build_agent(model, args.reasoning, args.max_tokens), model)
        for name in names:
            logger.info("Running %s with prompt '%s' on %d test cases...", model, name, len(items))
            orderDetails.FetchOrder_system_prompt = PROMPTS[name]  # the agent reads this when it builds each request
            result = langfuse.run_experiment(
                name="orderdetails-grid-benchmark", run_name=f"grid-{model}-{name}-{stamp}",
                description=f"model={model}, prompt={name}, reasoning={args.reasoning}",
                data=items, task=task, evaluators=[rb.score_item], run_evaluators=[rb.average_scores],
                max_concurrency=args.concurrency,
                metadata={"prompt": name, "model": model, "reasoning": args.reasoning})
            summary = {"model": model, "prompt": name}
            for run_score in result.run_evaluations:
                summary[run_score.name.removeprefix("avg_")] = run_score.value
            summary["failed"] = [{"id": r.item.id, "scores": {e.name: e.value for e in r.evaluations if e.value < 1},
                                  "reply": r.output["reply"]}
                                 for r in result.item_results if any(e.value < 1 for e in r.evaluations)]
            summaries.append(summary)
    orderDetails.FetchOrder_system_prompt = BASELINE
    langfuse.flush()

    # Pareto front: a cell is dominated when another cell has fact_recall at least as high and cost at most as
    # high, and is strictly better on one of the two. The cells left are the best trades of quality for cost.
    for s in summaries:
        s["pareto"] = not any(
            o["fact_recall"] >= s["fact_recall"] and o["cost_usd"] <= s["cost_usd"]
            and (o["fact_recall"] > s["fact_recall"] or o["cost_usd"] < s["cost_usd"]) for o in summaries)
    header = f"{'':<2}{'model':<14}{'prompt':<12}" + "".join(f"{m:>16}" for m in rb.METRICS) + f"{'seconds':>10}{'$/1k asks':>11}"
    print("\n" + header + "\n" + "-" * len(header))
    for s in summaries:
        print(f"{'*' if s['pareto'] else ' ':<2}{s['model']:<14}{s['prompt']:<12}" + "".join(f"{s[m]:>16.3f}" for m in rb.METRICS) + f"{s['seconds']:>10.2f}{s['cost_usd'] * 1000:>11.2f}")
    print("\n* = Pareto front: no other cell has higher-or-equal fact_recall at lower-or-equal cost.")
    print("Cost is counted from the token usage the model returned and the PRICES table in run_benchmark.py.")
    print("Langfuse > Datasets > " + args.dataset + " > Runs has the same runs with its own token and cost numbers.")

    if args.save:
        out = rb.HERE / "output"
        out.mkdir(exist_ok=True)
        path = out / f"grid_benchmark_{stamp}.json"
        path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        logger.info("Saved %s", path)


if __name__ == "__main__":
    try:
        main()
    except rb.BenchmarkError:
        sys.exit(1)
