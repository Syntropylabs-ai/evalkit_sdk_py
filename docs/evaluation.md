# Evaluation runs and offline evaluation

The reference for `evaluate()`, `Eval()` and the `evalkit eval` command. The docs site covers the rows that agent evaluators read, in [Eval() rows for agent evaluators](https://syntropylabs.ai/docs/sdk/python#eval-agent-rows), and what runs, gates and comparisons are, in [Concepts](https://syntropylabs.ai/docs/core-concepts#evaluation).

## Offline evaluation

`evaluate()` scores an output locally with deterministic metrics. It calls no judge model, so there is no judge-model cost. It works without `init()`. After `init()`, it also sends the scores as an `eval_result` span.

```python
scores = evalkit.evaluate(
    output="Your return window is 30 days.",
    input="What is the return policy?",
    expected_tools=["search_knowledge_base"],
    tool_calls=[{"name": "search_knowledge_base"}],
    constraints={"required_terms": ["return", "30"]},
)
# → {"tool_trajectory": 1.0, "tool_f1": 1.0, "tool_correctness": 1.0,
#    "response_match": 1.0, "constraint_compliance": 1.0}
```

It returns only the metrics that your arguments allow:

| Metric | Computed when |
| --- | --- |
| `tool_trajectory` | `expected_tools` is not empty |
| `tool_f1` | `tool_calls` or `expected_tools` is not empty |
| `tool_correctness` | `expected_tools` is not empty |
| `response_match` | `constraints` has `required_terms` (or `requiredTerms`) |
| `constraint_compliance` | `constraints` is not empty |
| `contextual_precision`, `contextual_recall` | both `retrieved_context` and `expected_context` are given |

`metrics=` limits the result to the metrics you name. `input` and `expected_output` are accepted but not used in any score. `constraint_compliance` checks `required_terms`, `forbidden_terms`, `has_citations` and `slide_count`, one check each, and each key is also accepted in camelCase. The `forbidden_terms` check fails when the output contains any of them, case-insensitively.

The span is named `evaluation`. It has `evalkit.eval_type` set to `offline` and one `evalkit.metric.<name>` attribute per score. If the span cannot be sent, `evaluate()` still returns the scores.

## Evaluation runs

`evalkit.Eval()` runs your dataset through the platform's LLM-as-judge evaluators from code. The run is saved as an evaluation job. You can see it in the dashboard, compare it with earlier runs and gate on it. The server takes the judge's provider key from your project's model configuration, so the SDK never sends one.

```python
def answer(row):
    return my_agent(row["input"])

def exact_match(row, output):
    return 1.0 if output.strip() == row.get("expected", "").strip() else None

def length_budget(row, output):
    return {"score": len(output) / 400, "passed": len(output) <= 400, "reason": "400 chars"}

result = evalkit.Eval(
    "nightly-regression",
    data=[{"input": "What is the return policy?", "expected": "30 days"}, ...],
    task=answer,                                  # omit if rows already carry "output"
    evaluators=["665f0c1234567890abcdef12", exact_match, length_budget],
    judge_model="gpt-4o",                         # a model configuration name in your project
    baseline_job_id="665f0c1234567890abcdefaa",   # optional: compare against an earlier job
    gate={"minPassRate": 0.9, "maxRegressionsVsBaseline": 0},
)
print(result.url)                                 # printed once as the run starts, too
print(result.job_id, result.average_score, result.pass_rate, result.passed)
if result.passed is not True:                     # None = undecided: fail closed
    sys.exit(1 if result.passed is False else 2)
print(result.local_scores["exact_match"])         # one entry per row, None preserved
for row in result.results:
    print(row["rowIndex"], row["overallScore"], row["passed"], row["status"])
```

`task` turns a row into an output. Leave it out when the rows already have an `output`. `Eval()` also takes `judge_model_config_id`, `auto_baseline`, `hyperparameters`, `batch_size` (default 200), `timeout` (default 600 seconds) and `api_url`.

Without `baseline_job_id`, the server picks the baseline itself: the newest official run on the same rows, else the newest completed run on them. It never picks a run whose gate failed, nor a run of the same commit or pull request as this one. `Eval()` sends that as `revision`, read from the CI: `GITHUB_SHA` and, on a pull request, the number in `GITHUB_REF` (`refs/pull/<n>/merge`) on GitHub Actions; `CI_COMMIT_SHA` and `CI_MERGE_REQUEST_IID` on GitLab. Pass `revision={"commit": "<sha>", "pullRequest": "42"}` to set it yourself, or `revision={}` to send none. A retried pull request is then compared with main's run, not with its own earlier one. A server older than this field ignores it.

### Evaluators and collections by id

Every evaluator on the Evaluators page has an id, whether it comes from the gallery or is your own. So does every collection, and the Use in code button on either one copies its id. Put rule ids in `evaluators` and collection ids in `collections`. They mix freely with each other and with local scorers:

```python
import evalkit

evalkit.init(subscription_key="tk_live_...")   # Settings → This project → Environments

rows = [
    {
        "input": "How long do I have to return an item?",
        "output": "You can return it within 30 days of delivery.",
        "expected": "30 days from delivery",
        "context": "Items can be returned within 30 days of delivery.",
    },
    {
        "input": "Do you ship to Canada?",
        "output": "Yes, in 5 to 7 business days.",
        "expected": "Yes, 5-7 business days",
        "context": ["We ship to the US and Canada.", "Canadian orders arrive in 5-7 business days."],
    },
]

result = evalkit.Eval(
    "support-suite",
    data=rows,
    evaluators=["665f0c1234567890abcdef12"],     # rule ids
    collections=["665f0c1234567890abcdefc0"],    # collection ids
    judge_model="gpt-5-mini",   # only needed when a rule has no judge model of its own
)
print(result.url)
print(result.pass_rate, result.average_score, result.overall_scores)
```

- The server expands a collection into its rules, in the collection's order. A rule named twice runs once.
- A single collection is scored the way the dashboard scores it. Its weights, per-rule thresholds, aggregation (mean, weighted or min) and hard gates decide each row. Rule ids and local scorers next to it join as ordinary members at weight 1.
- Two or more collections have no single aggregation to follow. Every rule then runs once at weight 1 and passes on its own threshold, as rule ids alone do.
- Only the evaluators and collections of your key's organization are accepted, managed evaluators from the gallery included. Any other id is refused as if it did not exist: `HTTP Error 404: Evaluation rule(s) not found: <id>` or `Evaluator collection(s) not found: <id>`. A rule that a collection lists but your organization cannot use is reported with its collection.
- A server that predates collections is detected when the run opens. The SDK raises `RuntimeError` before it sends any row, so it never scores only the rule ids.
- A row's `context` holds its retrieved documents, as one string or a list of strings.

### How a run is sent

1. `POST /evaluation-runs` creates the run. It answers `{runId, url, ruleIds}`, where `ruleIds` lists the rules it will score once collections are expanded. The SDK prints the link once while the rows upload and returns it as `result.url`, with `result.run_id`. Set `EVALKIT_QUIET=1` to stop the link from printing.
2. `POST /evaluation-runs/{runId}/rows` appends the rows in batches of at most 200. `batch_size=` sets a smaller batch, a larger value is clamped to 200, and a value below 1 raises `ValueError`. Every row carries its absolute `rowIndex`, so the server recognizes a row it already has. When a batch fails with a network error or a 5xx response, the SDK sends the same payload again, up to 3 attempts in all, after 0.25 and 0.75 seconds. No row is counted twice. A 4xx response raises at once.
3. `POST /evaluation-runs/{runId}/complete` judges every row, applies the gate to the whole run and compares the run with the baseline. However many batches were uploaded, the run has one job, one gate verdict and one comparison.

Row fields are `input`, `output` (or a `task` that produces it), `expected`, `metadata` and `context`. `target` is still accepted in place of `expected`. `context` is sent inside `metadata.context`. Agent rows add `trace_id`, `session_id`, `messages`, `tools` and `system_prompt`, described next.

### Agent rows

Agent evaluators score the agent's turns and tool calls, not only its final answer. A row can give them those in one of three ways. On every kind of row, `input`, `output` and `expected` still feed the row-level metrics.

- A trace or session: `trace_id` or `session_id` points at a trace or session already recorded in the same project and environment as your subscription key. The server rebuilds the agent's turns, its tool calls with their arguments and results, the tools it declared and its system prompt, and scores the agent metrics on that. A trace that has not arrived yet (ingest lag) skips the agent metrics on that row, with a reason that says so.
- The conversation itself: `messages` in OpenAI chat format, with `tools` (OpenAI tool definitions) and `system_prompt` when you have them. Every agent metric can run on it, Parameter Validation included.
- Text only: a row with neither skips the agent metrics with the reason "This row has only text. Pass trace_id, session_id or messages to evaluate the agent's turns and tool calls."

Point at a session your agent already traced:

```python
rows = [{"input": "Where is order 42?", "output": "It shipped on Monday.", "session_id": "sess_8f2c"}]
```

Or pass the conversation, with its tool call and the tool's result:

```python
rows = [{
    "input": "Where is order 42?",
    "output": "Order 42 shipped on Monday.",
    "system_prompt": "You are a support agent. Look an order up before you answer.",
    "tools": [{
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Find an order by id",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
        },
    }],
    "messages": [
        {"role": "user", "content": "Where is order 42?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "lookup_order", "arguments": '{"order_id": "42"}'}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"status": "shipped", "date": "Monday"}'},
        {"role": "assistant", "content": "Order 42 shipped on Monday."},
    ],
}]

evalkit.Eval("support-agent", data=rows, evaluators=["665f0c1234567890abcdef12"])
```

The fields travel as the top-level row keys `traceId`, `sessionId`, `messages`, `tools` and `systemPrompt`, never inside `metadata`, and an empty string or list is left out. The SDK checks only the shape: `trace_id` and `session_id` must be non-empty strings, `messages` and `tools` lists and `system_prompt` a string. Anything else raises `TypeError` or `ValueError`, naming the row, before the run opens. The fallback for older servers does not carry these fields.

With SDK 0.3.2, put the same snake_case keys in `metadata` (`"metadata": {"session_id": "sess_8f2c"}`). The server reads them there too.

### Local scorers

`evaluators` can mix server rule ids with local scorers. A rule id is a 24-character hex MongoDB id from the Evaluators page. A local scorer is a callable `(row, output)` that runs in your process. Its result goes with the row as `localScores` and appears in the run results with the evaluator source `local`.

A scorer can return:

- a number, which is the score
- a bool, which gives a score of 1 or 0 and a pass or fail verdict
- `None`, which means the scorer does not apply to the row, so nothing is sent for it
- a mapping `{"score": ..., "passed": ..., "reason": ...}`, which sets all three

Any other return value raises `ValueError`. So does a run that has no server rule id in `evaluators` and no collection id in `collections`.

### Scores and the gate verdict

- `average_score` is the mean over the rows that produced a finite score. `pass_rate` is `passed / (passed + failed)`. Both are `None` when they are undefined, never 0.
- `result.passed` is `gate_result["passed"]`. That is `True`, `False`, or `None` when a check could not be decided. A check is undecided when there is no comparable baseline, when the run never scored a `perMetricMinScore` metric, or when every row errored. `result.passed` is also `None` when no gate was given.
- Gate on `passed is not True`. A check for `passed is False` lets an undecided run through.
- The result also has `name`, `dataset_hash`, `total_rows`, `counts`, `errored_rows`, `indeterminate_rows` and `scoring_version`.

### Errors and older servers

Each request times out after 600 seconds by default (`timeout=`). A 4xx or 5xx response raises `urllib.error.HTTPError`.

A 400 or 404 from `POST /evaluation-runs` itself, such as a validation error or an evaluator id that does not exist, raises `urllib.error.HTTPError`. Its message is the server's reason, and `exc.response_text` holds the first 8192 bytes of the response body. It is never mistaken for an older server.

Some deployments predate the append endpoints, and `POST /evaluation-runs/{runId}/rows` answers 404. The SDK then falls back to one call per batch. Each batch becomes its own job (`result.job_ids`), the totals are recomputed on the client, and with more than one batch `gate_result` and `comparison` are `None`.

Rows sent this way carry `target` and `context` as top-level fields. The SDK detects an older server once per client, not once per batch. A run with `collections` never falls back, because the fallback cannot carry them.

### Run evaluations in CI

The `evalkit eval` command makes the same run from the command line and turns the verdict into the exit code. A pipeline step then fails when the gate fails, and also when the gate cannot be decided.

```bash
evalkit eval run eval.json                          # a JSON config
evalkit eval run evals/checkout.py                  # a module: its `eval` attribute
evalkit eval run evals/checkout.py:smoke --json     # another attribute of it
evalkit eval run evals.checkout:smoke               # an importable module works too
evalkit eval gate <runId>                           # re-read the gate of a run made elsewhere
```

| Exit code | Meaning |
|---|---|
| `0` | `gate_result["passed"]` is `True`. |
| `1` | It is `False`. |
| `2` | Undecided: it is `None`, or the run had no gate. Pass `--allow-undecided` to exit with `0` here. |
| `3` | Anything that is not a verdict: the run could not be made or read (a bad config, an HTTP error, a missing key, a usage error), or the eval module crashed (an import, its `eval()`, the task). |

`1` and `2` only ever mean a verdict, so a CI step never reads a crash as a failed gate, or as an undecided one it may let through. On a crash the command prints the traceback and then `evalkit eval: <target> raised <Error>: <message> (exit 3)`. The command puts the module's own folder on the import path, not the current directory: a module that imports from the repository root needs `PYTHONPATH=.`, and the message says so when an import is missing.

`eval.json` holds the `Eval()` arguments in camelCase, so the same file works with the TypeScript CLI. The keys are `name`, `evaluators`, `collections`, `gate`, `judgeModel`, `baselineJobId`, `autoBaseline`, `hyperparameters`, `batchSize` and `timeoutMs`. The Python CLI also accepts `judgeModelConfigId`, `timeout` in seconds, `revision`, and the snake_case names. An unknown key is an error.

The rows go either inline as `data` or in a file named by `dataFile`. The file is a `.jsonl` file of rows, a `.json` array, or a JSON object with a `rows` array, and its path is resolved relative to the config. The rows must already contain their outputs:

```json
{
  "name": "checkout · ${GITHUB_SHA}",
  "dataFile": "rows.jsonl",
  "evaluators": ["665f0c1234567890abcdef12"],
  "judgeModel": "gpt-5-mini",
  "autoBaseline": true,
  "gate": { "minPassRate": 0.9, "maxRegressionsVsBaseline": 0 }
}
```

A module target is `path/to/file.py[:attr]` or `package.module[:attr]`, and `attr` defaults to `eval`. The attribute can be:

- a dict of `Eval()` keyword arguments, in snake_case or camelCase
- a callable with no arguments that returns such a dict, which is where a `task` and local scorers go
- the `EvalResult` of a callable that runs `evalkit.Eval()` itself

The key comes from `--key`, then `EVALKIT_API_KEY`, then `EVALKIT_SUBSCRIPTION_KEY`, then the key that `evalkit coding install` stored. The API base comes from `--api-url`, then `EVALKIT_API_URL`, then the coding endpoint with `/v1/otlp` removed. That endpoint is `EVALKIT_OTLP_ENDPOINT`, or the one `evalkit coding install` stored, or `https://api.syntropylabs.ai/v1/otlp`, so the base defaults to `https://api.syntropylabs.ai`.

The command prints the run link, the pass rate, the average score and the average per metric. Then it prints a table with one row per gate check, with columns for the check, its threshold, the actual value and the result (`passed`, `failed` or `undecided`). Last come the verdict and the exit code it maps to.

`--json` prints one object, to paste into a job summary or parse with `jq`. Its keys are `runId`, `jobId`, `url`, `name`, `totalRows`, `erroredRows`, `indeterminateRows`, `passRate`, `averageScore`, `overallScores`, `gate` (with `passed`, `checks` and `evaluatedAt`) and `verdict`. For example, in a GitHub Actions step:

```yaml
- run: evalkit eval run eval.json --json > eval-result.json
  env:
    EVALKIT_API_KEY: ${{ secrets.EVALKIT_API_KEY }}
```

`evalkit eval gate <runId>` reads `GET /evaluation-runs/{runId}` with the same key and applies the same exit codes. Use it when one job runs the evaluation and another decides. Its request times out after 30 seconds.
