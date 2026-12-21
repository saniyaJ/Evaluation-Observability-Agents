"""Runs the order-details benchmark: the same test cases against several OpenAI models,
one Langfuse experiment (dataset run) per model, so you can compare them in the Langfuse UI.

Scores written for every test case (1 = good, 0 = bad), all computed by code:
    fact_recall      share of the expected facts found in the reply
    all_facts        1 only when every expected fact is in the reply
    no_wrong_facts   1 when the reply has no value that belongs to another order
    right_tool       1 when the agent called the tool that holds the answer
    no_escalation    1 when the agent did not hand the case to a human (all test orders exist)
Tokens, cost and latency come from the Langfuse traces of each run.

Run from the project root (the agents write logs/ relative to the current folder):
    python evaluation/benchmark_data.py                 # once: builds the 30 orders and the test cases
    python evaluation/run_benchmark.py --upload-only    # puts the test cases in the Langfuse dataset
    python evaluation/run_benchmark.py --limit 4        # cheap smoke test: 4 test cases per model
    python evaluation/run_benchmark.py                  # full run: 60 test cases x 3 models
    python evaluation/run_benchmark.py --models gpt-5.4-mini --reasoning low --save



"""
import argparse
import json
import logging
import os
import re
import sys
import time
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

from langchain_openai import ChatOpenAI
from langfuse import Evaluation, get_client

from benchmark_data import DELIVERY_FILE, ITEMS_FILE, ORDERS_FILE

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agents"))
import orderDetails  

logger = logging.getLogger(__name__)

MODELS_TEST = "gpt-5.4,gpt-5.4-mini,gpt-5.4-nano"
DATASET_NAME = "orderdetails-benchmark"
METRICS = ["fact_recall", "all_facts", "no_wrong_facts", "right_tool", "no_escalation"]
REASONING_CHOICES = ["default", "none", "low", "medium", "high", "xhigh"]

tools_called = ContextVar("tools_called")  # tool names used by the test case running in this thread


class BenchmarkError(Exception):
    pass


def fail(message):
    logger.error(message)
    raise BenchmarkError(message)


class RecordedTool:
    """Same .invoke as the real tool, and notes which tool the model asked for."""

    def __init__(self, tool):
        self.tool = tool

    def invoke(self, args):
        tools_called.get().append(self.tool.name)
        return self.tool.invoke(args)


def build_agent(model, reasoning, max_tokens):
    """The real FetchOrderAgent, with a benchmark-only model setting.

    The agent's own ChatOpenAI uses temperature=0 and max_completion_tokens=500. GPT-5 models are
    reasoning models: they can refuse a temperature, and their hidden reasoning tokens count against
    max_completion_tokens, so 500 can leave an empty reply. Here: no temperature, a bigger cap,
    and the reasoning effort you choose."""
    agent = orderDetails.FetchOrderAgent(model_name=model)
    options = {"model": model, "max_completion_tokens": max_tokens}
    if reasoning != "default":
        options["reasoning_effort"] = reasoning
    agent.llm = ChatOpenAI(**options).bind_tools(orderDetails.TOOLS)
    return agent


def make_task(agent):
    def task(*, item, **kwargs):
        tools_called.set([])
        start = time.perf_counter()
        result = agent.run(item.input["message"])
        return {"reply": result["reply"] or "", "escalation": result["escalation"],
                "tools": tools_called.get(), "seconds": round(time.perf_counter() - start, 2)}
    return task


def score_item(*, input, output, expected_output, **kwargs):
    reply = output["reply"]
    facts = expected_output["facts"]
    missing = [f["label"] for f in facts
               if not any(re.search(p, reply, re.IGNORECASE | re.DOTALL) for p in f["patterns"])]
    # whole-word match, so "12.49" is not found inside "112.49"
    wrong = [v for v in expected_output["forbidden"]
             if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", reply, re.IGNORECASE)]
    wanted = expected_output["expected_tools"]
    return [
        Evaluation(name="fact_recall", value=(len(facts) - len(missing)) / len(facts),
                   comment="missing: " + ", ".join(missing) if missing else "all facts found"),
        Evaluation(name="all_facts", value=0.0 if missing else 1.0,
                   comment="empty reply" if not reply.strip() else None),
        Evaluation(name="no_wrong_facts", value=0.0 if wrong else 1.0,
                   comment="wrong: " + ", ".join(wrong) if wrong else None),
        Evaluation(name="right_tool", value=1.0 if all(t in output["tools"] for t in wanted) else 0.0,
                   comment=f"called {output['tools']}, wanted {wanted}"),
        Evaluation(name="no_escalation", value=1.0 if output["escalation"] is None else 0.0),
    ]


def average_scores(*, item_results, **kwargs):
    averages = []
    for name in METRICS:
        values = [e.value for r in item_results for e in r.evaluations if e.name == name]
        averages.append(Evaluation(name=f"avg_{name}", value=sum(values) / len(values) if values else None))
    seconds = [r.output["seconds"] for r in item_results]
    averages.append(Evaluation(name="avg_seconds", value=sum(seconds) / len(seconds) if seconds else None))
    return averages


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=MODELS_TEST, help="comma separated OpenAI model ids")
    parser.add_argument("--reasoning", default="none", choices=REASONING_CHOICES,
                        help="reasoning effort for every model; 'default' leaves it to OpenAI (default: none)")
    parser.add_argument("--max-tokens", type=int, default=2000, help="max_completion_tokens, reasoning included")
    parser.add_argument("--dataset", default=DATASET_NAME, help="Langfuse dataset name")
    parser.add_argument("--limit", type=int, help="only the first N test cases (smoke test)")
    parser.add_argument("--concurrency", type=int, default=5, help="test cases running at the same time")
    parser.add_argument("--upload-only", action="store_true", help="create the dataset and stop")
    parser.add_argument("--save", action="store_true", help="write output/benchmark_<time>.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    needed = ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"]
    if not args.upload_only:
        needed.append("OPENAI_API_KEY")
    missing = [n for n in needed if not os.environ.get(n, "").strip()]
    if missing:
        fail("Set " + ", ".join(missing) + ".")
    if not ITEMS_FILE.exists():
        fail(f"{ITEMS_FILE.name} not found. Run benchmark_data.py first.")

    langfuse = get_client()
    items = json.loads(ITEMS_FILE.read_text(encoding="utf-8"))
    langfuse.create_dataset(name=args.dataset, description="Order details / tracking questions with expected facts",
                            metadata={"orders": str(len(set(i["metadata"]["order_id"] for i in items)))})
    for item in items:  # the fixed id makes a second upload update the item instead of duplicating it
        langfuse.create_dataset_item(dataset_name=args.dataset, id=item["id"], input=item["input"],
                                     expected_output=item["expected_output"], metadata=item["metadata"])
    logger.info("Dataset '%s': %d test cases uploaded", args.dataset, len(items))
    if args.upload_only:
        langfuse.flush()
        return

    # the agent's tools read their data through these module values: point them at the benchmark files
    orderDetails.DATA_DIR = ORDERS_FILE.parent
    orderDetails.ORDER_FILE = ORDERS_FILE.name
    orderDetails.DELIVERY_FILE = DELIVERY_FILE.name
    orderDetails.TOOL_MAP = {name: RecordedTool(tool) for name, tool in orderDetails.TOOL_MAP.items()}

    dataset_items = langfuse.get_dataset(args.dataset).items
    if args.limit:
        dataset_items = dataset_items[:args.limit]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    summaries = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        logger.info("Running %s on %d test cases...", model, len(dataset_items))
        result = langfuse.run_experiment(
            name="orderdetails-benchmark", run_name=f"{model}-{stamp}",
            description=f"{model}, reasoning={args.reasoning}, max_completion_tokens={args.max_tokens}",
            data=dataset_items, task=make_task(build_agent(model, args.reasoning, args.max_tokens)),
            evaluators=[score_item], run_evaluators=[average_scores],
            max_concurrency=args.concurrency, metadata={"model": model, "reasoning": args.reasoning})
        summary = {"model": model}
        for run_score in result.run_evaluations:
            summary[run_score.name.removeprefix("avg_")] = run_score.value
        summary["failed"] = [{"id": r.item.id, "scores": {e.name: e.value for e in r.evaluations if e.value < 1},
                              "reply": r.output["reply"]}
                             for r in result.item_results
                             if any(e.value < 1 for e in r.evaluations)]
        summaries.append(summary)
    langfuse.flush()

    header = f"{'model':<20}" + "".join(f"{m:>16}" for m in METRICS) + f"{'seconds':>10}"
    print("\n" + header + "\n" + "-" * len(header))
    for s in summaries:
        print(f"{s['model']:<20}" + "".join(f"{s[m]:>16.3f}" for m in METRICS) + f"{s['seconds']:>10.2f}")
    print("\nTokens, cost and latency per run: Langfuse > Datasets > " + args.dataset + " > Runs")

    if args.save:
        out = HERE / "output"
        out.mkdir(exist_ok=True)
        path = out / f"benchmark_{stamp}.json"
        path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        logger.info("Saved %s", path)


if __name__ == "__main__":
    try:
        main()
    except BenchmarkError:
        sys.exit(1)
