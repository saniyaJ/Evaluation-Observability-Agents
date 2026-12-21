# Evaluation and Traces

Tracing, trace analysis and evaluation for an LLM agent. The project uses an ecommerce [Customer Support Agent](https://github.com/saniyaJ/customerTriageAgent) as its base: the agent is the system being traced and evaluated.

What this project adds on top of the support agent:

| Part | Folder | What it is for |
|---|---|---|
| Tracing | `agents/observability.py` and the warning signals in the agents | Records every customer message in Langfuse and marks things that went wrong |
| Trace analysis | `tracing_analysis/` | Reads the traces back and finds expensive, looping or suspicious conversations |
| Evaluation | `evaluation/` | Compares OpenAI models and prompts on a fixed set of test cases |

The support agent itself is a separate project (CustomerTriageAgent). This project expects its code in an `agents/` folder next to `evaluation/` and `tracing_analysis/` (the evaluation imports `orderDetails.py` from there). This README describes only what is needed to understand the tracing and evaluation.

---

## 1. The base: the customer support agent

The agent answers questions about orders, payments and billing, and delivery problems, and hands the case to a human when it cannot or should not decide alone. One customer message goes through a fixed path, one agent per message:

```
customer message
   -> input guard (NeMo Guardrails)
   -> Router
        -> OrderDetails      what was ordered, amount paid, where the parcel is
        -> PaymentBilling    payments, charges, billing questions
        -> DeliveryIssue     late, missing, wrong or damaged items
        -> EscalationHuman   severe or unclear messages, creates a support ticket
   -> output guard
   -> reply
```

## 2. Tracing

Every customer message is one trace in **Langfuse**. All tracing code is in one file, `agents/observability.py`. Other files call its small functions and never import Langfuse directly, so tracing can be switched off in one place. If tracing fails, the customer reply is not affected.

What a trace contains:
- The whole request as the root, with the thread id as the **session**, so a full conversation is grouped.
- Each agent step and each tool call, with its input and output.
- Token usage and cost per model call, recorded by the LangChain callback.
- Plain helper steps (for example ticket creation) shown as their own steps through the `@observed` decorator.

### Warning signals

A tool can report that something worked but looks wrong. It adds a `warnings` list to its result, built with `make_warning(code, message, detail)` in `agents/observability.py`. The trace records the tool result as it was returned, so the warning is visible on that tool's own step in Langfuse. The agent loop then removes `warnings` before the model sees the result (`_without_warnings` in `agents/deliveryIssue.py`), so the model's behaviour does not change.

Warnings in use, all in `agents/deliveryIssue.py`:

| Code | Raised when |
|---|---|
| `no_order_found` | The order id the customer gave does not exist |
| `item_not_in_order` | Nothing the customer named matches a product in the order |
| `no_wrong_product` | The customer reports a wrong product, but the product they describe was not wrongly delivered (the item received matches the order) |

Errors (such as a missing or badly formatted order id) are returned in the tool result as `error`. Analysis of error-level traces is the next layer to build.

---

## 3. Analysis with traces (`tracing_analysis/`)

It read traces back from Langfuse through its Observations API and report on them. Each analysis is one file with its own options and report. They share one connection file.

| File | What it finds |
|---|---|
| `connect_traces.py` | Connects to Langfuse and fetches observations with date, field and limit filters. Not run on its own. |
| `high_token_traces.py` | Traces with high token use or cost, so expensive conversations can be reviewed. |
| `analysis_too_many_tool_calls.py` | Traces where the agent made more than 2 tool calls (the limit can be changed), which points to loops or confused tool use. Shows every call with its input and output. |
| `analysis_no_wrong_product.py` | Traces that carry the `no_wrong_product` warning. |
| `warning_traces.py` | Traces that carry the `no_order_found` warning (the code can be changed with an option). |

Warning and tool-call reports show, for each trace: trace id, thread id, customer message, reply, and the tool input, tool output and warning details. Results can be saved as JSON in `tracing_analysis/output/`.

Needs `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`. These scripts were checked against a local stand-in server, not yet against real Langfuse Cloud traces.

---

## 4. Evaluation (`evaluation/`)

The evaluation compares OpenAI models and system prompts for the **OrderDetails** agent. It is built on Langfuse datasets and experiments, so every run can be opened and compared in the Langfuse UI.

### Dataset

- A separate **knowledge base** of **30 generated orders** with 68 delivery events (`evaluation/data/`), in the same shape as the real data files. The real data is not touched.
- The mix covers delivered, out for delivery and in transit orders, and 3 orders with no tracking yet.
- **60 test cases**: for each order, one question about the order details and one about where the parcel is.
- The **expected answers are computed from the order data by code**, not typed by hand and not written by a model. They are exact facts: dates, product names, quantities, unit prices, total paid, status, locations.
- Built by `benchmark_data.py`. The same seed gives the same files every time.

### Metrics (all computed by code, no model as judge)

| Metric | Meaning |
|---|---|
| `fact_recall` | Share of the expected facts found in the reply |
| `all_facts` | 1 only when every expected fact is in the reply |
| `no_wrong_facts` | 1 when the reply has no product, place, amount or order id that belongs to another order |
| `right_tool` | The agent called the tool that holds the answer |
| `no_escalation` | The agent did not hand a valid order to a human |

Time per question and cost per 1,000 questions are shown too. Cost is counted from the token usage returned by the model and a price table in `run_benchmark.py`. Check the prices against OpenAI's list before relying on it.

### Experiments

| Script | Question it answers | Runs |
|---|---|---|
| `run_benchmark.py` | Which model does best? Same prompt, three models: `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano` | 3 |
| `run_prompt_benchmark.py` | Which prompt does best? One model, five prompts: `baseline` (the current one), `short`, `complete`, `checklist`, `fewshot` | 5 |
| `run_model_prompt_pareto.py` | Which model and prompt pair is worth using? Every model with every prompt, with a **Pareto front** (a pair is marked when no other pair has equal or higher fact recall at equal or lower cost) | 15 |

Every run is a Langfuse experiment on the same dataset, named after its model and prompt, so tokens, cost and latency can be compared in Langfuse under Datasets, then Runs.



## Setup

Environment variables (in `.env`): `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`. Tracing switches off when `LANGFUSE_TRACING_ENABLED=false` or a key is missing.

Run the evaluation from the project root, in this order: `benchmark_data.py`, then `run_benchmark.py --upload-only`, then any of the three benchmark scripts. Add `--limit 4` for a cheap first check.


