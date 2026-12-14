# Feedback, rewards and prompts

The reference for `evalkit.feedback()`, `evalkit.reward()` and `evalkit.prompts`. The docs site describes scores and prompt versions in [Concepts](https://syntropylabs.ai/docs/core-concepts#datasets-review-and-simulation), not these calls.

## Feedback and rewards

`evalkit.feedback()` attaches a human or end-user signal to a trace that your app already produced. The call goes to the control plane with your subscription key. The feedback is stored as a score on the trace, beside the judge scores. RL dataset builds can use it as a reward source.

```python
import evalkit

evalkit.feedback(trace_id, "thumbs", True, comment="answered in one line", user_id="u_42")
evalkit.feedback(trace_id, "rating", 4, session_id="s_9")
evalkit.feedback(trace_id, "text", "too verbose", span_id=span_id)
evalkit.reward(trace_id, 0.8, name="task_reward")
```

| Kind | Value | Stored as |
|---|---|---|
| `thumbs` | `True` or `False`, `"up"` or `"down"`, or 1 or 0 | 1 or 0 |
| `rating` | A number from 1 to 5 | The number |
| `reward` | A number from 0 to 1 | The number |
| `text` | A non-empty string | The text |

The server rejects any other value with a 400 error, such as `rating must be a number in [1, 5]`.

The score's source is `end_user` when you pass `user_id`, and `sdk` otherwise. This applies to every kind.

The score is named `reward` for a reward and `feedback:<kind>` for the other kinds, for example `feedback:thumbs`. Pass `name=` to choose another name. With `span_id`, the score is attached to that span. Without it, the score is attached to the trace.

`evalkit.reward(trace_id, value, **kwargs)` sends a `reward`. Both functions take the optional keyword arguments `comment`, `user_id`, `session_id`, `span_id`, `name`, `api_url` and `timeout` (default 30 seconds). The request goes to `/v1/feedback` on the `api_url` argument, then `EVALKIT_API_URL`, then the `api_url` given to `init()`.

The SDK raises `ValueError` for an unknown kind, a missing `trace_id`, an empty text value, or a rating or reward that is not a number. A bool does not count as a number here. A failed request raises too. Like every control-plane call, the request is recorded as an `http_call` span.

## Prompts

`evalkit.prompts.get()` fetches a versioned prompt from the registry. You can compile its `{{variables}}` and stamp the LLM calls it drives, so the UI shows usage per prompt version. Reads go to the control plane with your subscription key, and the SDK caches each read for `cache_ttl` seconds.

```python
import evalkit

prompt = evalkit.prompts.get("support_agent_system", label="production")
messages = prompt.compile({"customer": "Ada", "plan": "pro"})

with prompt.stamped():
    client.chat.completions.create(model=prompt.config.get("model", "gpt-4o-mini"), messages=messages)

evalkit.Eval("support-golden", data=rows, evaluators=[RULE_ID], hyperparameters=prompt.hyperparameters())
```

- `evalkit.prompts.get(name, *, label=None, version=None, variables=None, api_url=None, cache_ttl=60.0, timeout=30.0, stale_if_error=86400.0)` fetches a prompt. Pass `label` or `version`, not both, or it raises `ValueError`. The server picks the version: the given `version`, else the given `label`, else the `production` label, else the latest version. With `variables`, the server compiles the template, and the SDK compiles it locally if the server did not. Calls for one prompt that arrive while it is being fetched, from any thread, share that fetch. When a refresh gets no answer, a 408, a 429 or a 5xx, the cached copy is served, with a warning on the `evalkit` logger, for up to `stale_if_error` seconds past its TTL, and the next try is 10 seconds later; `stale_if_error=0` raises instead. A refusal (401, 403, 404, 400) is always raised.
- `prompt.template`, `prompt.variables`, `prompt.config`, `prompt.semver` and `prompt.labels` are what the registry stores.
- `prompt.compile(variables)` substitutes Mustache-style variables locally. Strings go in as they are, numbers and booleans as text, and objects as JSON. A missing variable raises `ValueError`, which names every missing one.
- `with prompt.stamped():`, or `prompt.stamp()` and then `prompt.unstamp()`, stamps every `llm_call` span created in that context. The span gets `prompt.ref` (`name@version`), `prompt.name` and `prompt.version`. Attributes you set yourself win.
- `prompt.hyperparameters()` returns `{"promptName", "promptVersion"}` for `Eval(...)`, so the run links to the prompt version.
- `evalkit.prompts.clear_cache()` drops the cached reads, for tests and hot reloads.
