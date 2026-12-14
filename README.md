# EvalKit Python SDK

EvalKit is the Python SDK for [SyntropyLabs](https://syntropylabs.ai): tracing, simulation and evaluation for AI agents, and voice bot tests. One `init()` call instruments the model clients, agent frameworks, HTTP clients and databases it finds installed.

## Install

```bash
pip install syntropylabs-evalkit
```

It needs Python 3.9 or later, and you import it as `evalkit`.

## Quickstart

This program sends one OpenAI call to SyntropyLabs as a trace. Save it as `quickstart.py`:

```python
import os

import evalkit
from openai import OpenAI

evalkit.init(subscription_key=os.environ["EVALKIT_SUBSCRIPTION_KEY"], service_name="quickstart")

reply = OpenAI().chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Say hello in five words."}],
)
print(reply.choices[0].message.content)
```

Run it with your Environment's key and an OpenAI key:

```bash
pip install openai
export EVALKIT_SUBSCRIPTION_KEY=tk_live_...
export OPENAI_API_KEY=sk-...
python quickstart.py
```

The key is in the [console](https://syntropylabs.ai/auth): choose Settings in the sidebar footer, then This project, then Environments. Spans are exported in the background, and whatever is still queued is sent when the program exits. The call then appears on the Traces page with its prompt, completion, tokens and latency.

## What you can do next

- Set up your web or agent framework: FastAPI, Flask, Django, Litestar, LangChain and LangGraph, LlamaIndex, Strands Agents, MCP clients, Google ADK or the Claude Agent SDK ([Supported frameworks](https://syntropylabs.ai/docs/integrations/web-frameworks)).
- Group traces into conversations, users and named agents with `evalkit.session()` and `evalkit.set_agent()` ([Sessions and agents](https://syntropylabs.ai/docs/sdk/python#sessions-and-agents)).
- Run evaluations in CI: `evalkit eval run eval.json` exits with 1 when the run's gate fails ([Run evaluations in CI](https://github.com/Syntropylabs-ai/evalkit_sdk_py/blob/main/docs/evaluation.md#run-evaluations-in-ci)).
- Play simulated users against your agent with `generate_scenarios()` and `simulate_user()` ([Scenario simulation](https://syntropylabs.ai/docs/sdk/python#scenario-simulation)).
- Trace the sessions of Claude Code, Codex, Gemini CLI, Cursor, Windsurf or OpenCode with `evalkit coding install` ([Trace a coding agent](https://syntropylabs.ai/docs/coding-agents)).
- Test a voice bot over its WebSocket. With `pip install "syntropylabs-evalkit[voice]"`, `evalkit voice-test check --url ws://localhost:8765/ws --format pcm16 --sample-rate 16000` checks that the bot answers, with no key and no account ([Test a voice bot](https://syntropylabs.ai/docs/voice)).
- Keep a share of traces, or keep prompts and other content out of them ([sampling](https://syntropylabs.ai/docs/sdk/configuration#sampling), [content capture](https://syntropylabs.ai/docs/sdk/configuration#content-capture), [mask hooks](https://syntropylabs.ai/docs/sdk/configuration#mask-hooks)).
- Read failed spans with their stack frames, source lines and causes ([Errors and stack traces](https://syntropylabs.ai/docs/sdk/errors)).
- Add EvalKit to an app that already runs OpenTelemetry ([OpenTelemetry and distributed tracing](https://syntropylabs.ai/docs/integrations/distributed-tracing)).

## Configuration

| Variable | Effect |
| --- | --- |
| `EVALKIT_SUBSCRIPTION_KEY` | The Environment's key. `init()` takes it as `subscription_key`, as in the quickstart; `evalkit eval` and `evalkit voice-test` read the variable themselves. |
| `EVALKIT_API_URL` | The SyntropyLabs API that `Eval()`, feedback, prompts, simulations and voice test runs call. Traces go to `init(base_url=...)`, which defaults to `https://api.syntropylabs.ai`. |
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | The share of traces kept when `init()` has no `sample_rate`: `parentbased_traceidratio` with `0.1` keeps about one in ten. Model calls, tool calls and failed spans are always kept. |
| `EVALKIT_CAPTURE_CONTENT` | `false` keeps prompts, completions, bodies, tool arguments and SQL text out of every span. Tokens, latency and cost are still recorded. |
| `EVALKIT_DISABLED` | `true` turns the SDK off: nothing is recorded, patched or sent. |

An argument passed to `init()` wins over its variable. Every option and variable is in [Configuration and privacy](https://syntropylabs.ai/docs/sdk/configuration).

## Links

- [Documentation](https://syntropylabs.ai/docs)
- Reference that is not on the docs site yet: [evaluation runs](https://github.com/Syntropylabs-ai/evalkit_sdk_py/blob/main/docs/evaluation.md), [feedback and prompts](https://github.com/Syntropylabs-ai/evalkit_sdk_py/blob/main/docs/feedback-and-prompts.md), [simulation](https://github.com/Syntropylabs-ai/evalkit_sdk_py/blob/main/docs/simulation.md), [tracing details](https://github.com/Syntropylabs-ai/evalkit_sdk_py/blob/main/docs/tracing.md), [coding agents](https://github.com/Syntropylabs-ai/evalkit_sdk_py/blob/main/docs/coding-agents.md) and [voice tests](https://github.com/Syntropylabs-ai/evalkit_sdk_py/blob/main/docs/voice-testing.md)
- [Changelog](https://github.com/Syntropylabs-ai/evalkit_sdk_py/blob/main/CHANGELOG.md)
- [Issues](https://github.com/Syntropylabs-ai/evalkit_sdk_py/issues)
- License: [Apache-2.0](https://github.com/Syntropylabs-ai/evalkit_sdk_py/blob/main/LICENSE)
