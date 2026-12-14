# EvalKit Python SDK

EvalKit is the SyntropyLabs SDK for Python LLM applications. It traces what your application does and sends the traces to [SyntropyLabs](https://syntropylabs.ai). It can also run simulated users against your agent and evaluate the answers.

One call to `init()` instruments your LLM clients, HTTP calls, database queries and logging.

## Install

```bash
pip install syntropylabs-evalkit
```

The package is named `syntropylabs-evalkit`, and you import it as `evalkit`. It needs Python 3.9 or later. It also installs the `evalkit` command, which runs evaluations in CI, tests voice bots and connects coding agents.

## Contents

- [Quick start](#quick-start)
- [What gets traced](#what-gets-traced)
- [Streaming latency (time to first token)](#streaming-latency-time-to-first-token)
- [Streaming HTTP response bodies](#streaming-http-response-bodies)
- [Request and response headers](#request-and-response-headers)
- [Web frameworks](#web-frameworks)
- [Voice bots: Pipecat and LiveKit Agents](#voice-bots-pipecat-and-livekit-agents)
- [Testing your voice bot](#testing-your-voice-bot)
- [Trace your own code](#trace-your-own-code)
- [Manual spans](#manual-spans)
- [Keeping things out of traces](#keeping-things-out-of-traces)
- [Errors](#errors)
- [Identity](#identity)
- [Offline evaluation](#offline-evaluation)
- [Evaluation runs](#evaluation-runs)
- [Feedback and rewards](#feedback-and-rewards)
- [Prompts](#prompts)
- [Scenario simulation](#scenario-simulation)
- [Coding agents](#coding-agents)
- [Content capture and masking](#content-capture-and-masking)
- [Configuration](#configuration)

## Quick start

```python
import evalkit

evalkit.init(
    subscription_key="tk_live_...",   # Settings → This project → Environments
    service_name="my-service",
)

# Every OpenAI / Anthropic / HTTP / DB call from here on is traced automatically.
from openai import OpenAI

resp = OpenAI().chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

Your subscription key is on the Environments page of the SyntropyLabs console. To open it, choose Settings in the sidebar footer, then Environments under This project.

Call `init()` once, as early as you can. Trace context, including the trace ID, then carries over to threads and async tasks without extra code.

A second call to `init()` returns the client from the first call and ignores its arguments.

Until `init()` has run, most SDK functions raise `RuntimeError("[evalkit] call evalkit.init() before using the SDK")`. The identity and agent helpers, `session()`, `current_trace_id()`, `with_trace()` and `evaluate()` work without it.

Spans wait in a queue. A background thread exports them in batches, and the queue is flushed when your program exits.

## What gets traced

`init()` instruments these libraries when they are installed. You do not need to call anything else.

- LLM clients: OpenAI (Chat Completions and Responses), Anthropic, Bedrock (`boto3` and `aiobotocore`), Google GenAI, Google AI (`google.generativeai`), Cohere, Mistral, Groq and Ollama. Anthropic on Vertex (`AnthropicVertex`) and Google GenAI in Vertex mode are included.
- Agent frameworks: LangChain and LangGraph (through LangChain callbacks), LiteLLM, LlamaIndex, Google ADK, the Claude Agent SDK, and tool calls from MCP clients.
- Vector stores: Pinecone, Qdrant, Chroma and Weaviate.
- Voice: OpenAI audio and Realtime, ElevenLabs, AssemblyAI and Google GenAI Live. Pipecat and LiveKit Agents bots need one call each; see [Voice bots](#voice-bots-pipecat-and-livekit-agents).
- HTTP: `requests`, `httpx`, `httpx2` and `aiohttp`, with method, URL, status, latency, headers and bodies. Health and readiness probes (`/health`, `/healthz`, `/health/live`, `/readyz`, `/livez`) are left out, matched by whole path segment.
- Databases: Redis, PyMongo (Motor included), asyncpg, psycopg 3, psycopg2 and PyMySQL, with query text and latency. psycopg2 also records each `connect()` as a `postgresql CONNECT` span, with `db.name`, `server.address` and `server.port`. A statement SQLAlchemy already records (through its OpenTelemetry instrumentation or `patch_sqlalchemy_engine`) is not recorded a second time by the driver underneath.
- Logging: records from Python's `logging` module. See [Logging](#logging).
- Your code: every public module-level function in your app's source tree, for application performance monitoring (APM). This is on by default. See [Trace your own code](#trace-your-own-code).

A few cases need a call of their own:

- The Vertex AI SDK's `GenerativeModel` (from `vertexai`) is not patched automatically. Call `evalkit.patch_vertex_generative_model(model)` on each model.
- SQLAlchemy is traced by its OpenTelemetry instrumentor when EvalKit creates the tracer provider. See [Spans from other OpenTelemetry instrumentors](#spans-from-other-opentelemetry-instrumentors). Otherwise, call `evalkit.patch_sqlalchemy_engine(engine)` or `evalkit.patch_async_sqlalchemy_engine(async_engine)`.

### Logging

Each record at `WARNING` or above that reaches the root logger becomes a `log` span, as if EvalKit had a handler there. It has none: `init()` changes no handler, formatter, filter or level, so your log output stays exactly as it was, `logging.basicConfig()` called after `init()` still configures the root logger, and an app with no handlers keeps Python's own output for warnings. A logger with `propagate=False` is not recorded unless you add an `EvalKitLoggingHandler` to it (`evalkit.install_logging_handler(client, logger_name)`, which adds only that handler).

Recording a log line never costs your app much:

- Only records at `log_level` and up are recorded, `WARNING` by default. Pass `log_level=logging.INFO` (or a name, `"INFO"`) to `init()`, or set `EVALKIT_LOG_LEVEL=INFO`, to record more.
- At most `log_rate_limit` records a second become spans, 50 by default, so a loop that logs on every pass records the first records of each second. The rest are counted in `evalkit.stats()["dropped_rate_limited"]`.
- A message longer than 8 KiB keeps its start and its end around a `…[cut N bytes]…` marker, and `evalkit.truncated.log.message` holds its full size in bytes.
- The SDK's own `evalkit` loggers are never recorded.

The span's operation is `log.<LEVEL>`, for example `log.ERROR`. Records at `ERROR` or above get status `ERROR`. The span has `log.level`, `log.message`, `log.logger`, `log.filename`, `log.lineno` and `log.funcname`. When the record has exception info, it carries the exception as described in [Errors](#errors), with `exception.escaped` false, and also `error.message` and `error.stack`. A warning logged with an exception keeps status `OK`.

Every record also carries `trace_id` and `span_id`, so a format of your own can show them, for example `%(asctime)s %(levelname)s [%(trace_id)s] %(name)s: %(message)s`. A `trace_id` you pass in `extra=` is kept.

### Forked workers

A process forked after `init()` exports its own spans: gunicorn with `--preload`, `multiprocessing` with the `fork` start method, and Celery's prefork pool. The child starts its own export thread with new locks and an empty queue (what the parent had queued is the parent's to send), so its spans go out while it runs. A `multiprocessing` child, which ends without running `atexit`, also flushes as it ends. A Celery prefork child ends through billiard's own exit path, so send its last batch from a signal handler:

```python
from celery.signals import worker_process_shutdown

@worker_process_shutdown.connect
def flush_traces(**_):
    evalkit.flush()
```

Workers that import the app themselves (uvicorn `--workers`, the `spawn` and `forkserver` start methods) call `init()` on their own.

### Shutdown

What is queued when the process ends is sent by an `atexit` flush that takes at most 3 seconds, so a receiver that is down never holds up a deploy. uvicorn ends a worker (on `--workers`, `--reload` or a deploy) by re-raising the signal that stopped it, which runs no `atexit`, so the ASGI integrations flush on the lifespan shutdown, before the app reports it complete: `EvalKitMiddleware`, `create_litestar_middleware()` (Litestar answers the lifespan before any middleware, so the flush is made on the `Litestar` class) and `EvalKitDjangoMiddleware` under ASGI (Django's ASGI handler refuses the lifespan, so the SDK answers it for the handler). `init()` also chains SIGTERM and SIGINT: a handler your app installed is called as before, and where the default action would end the process without `atexit`, the queue goes out first and the signal then ends the process as it would have.

`evalkit.flush(timeout=5.0)` sends the queue now and waits at most `timeout` seconds; it returns whether the receiver took everything and never raises.

### Claude Agent SDK

The Claude Agent SDK runs the model in a subprocess, which the in-process patches cannot see. EvalKit wraps `claude_agent_sdk.query()` and `ClaudeSDKClient.receive_response()` and reads the tokens and cost from the final `ResultMessage`.

Each call becomes an `llm_call` span named `claude_agent_sdk.query`, with provider `anthropic`. Besides the tokens, it records the cost as `llm.cost_usd`, plus `gen_ai.finish_reason`, `llm.api_latency_ms` (the SDK's `duration_api_ms`) and `llm.num_turns`. `latency_ms` is the wall-clock time that EvalKit measures.

`init()` replaces `query` on the `claude_agent_sdk` module. A `from claude_agent_sdk import query` that runs before `init()` keeps the original function, so call `init()` first or call `claude_agent_sdk.query(...)`. `receive_response()` is patched on the class, so import order does not matter for it.

`init()` does this when `claude_agent_sdk` is installed. If you install it later, call `evalkit.patch_claude_agent_sdk()`.

### Spans from other OpenTelemetry instrumentors

EvalKit also receives spans from OpenTelemetry instrumentation. How it does so depends on whether your app already has a tracer provider.

If it has none, `init()` creates one with your `service_name` and makes it the global provider. It then registers every installed OpenTelemetry instrumentor except those on a skip list. The list holds the LLM, web framework, HTTP and database libraries that EvalKit instruments itself. It also holds Replicate and Transformers, which EvalKit has no patches for.

SQLAlchemy and urllib3 are not on the skip list, and their instrumentors are installed with the SDK, so their spans arrive this way.

If your app already has a tracer provider, `init()` adds EvalKit's span processor to it and registers no instrumentors. If that provider rejects span processors, EvalKit logs a warning and receives no OpenTelemetry spans from it.

EvalKit drops these OpenTelemetry spans, because they would repeat its own:

- spans from the scopes it owns: Bedrock runtime calls through botocore, the databases it patches, `requests`, `httpx` and `aiohttp`
- ASGI event spans
- spans from the Google ADK scope `gcp.vertex.agent`

A bridged span keeps its kind, its error description, its events, and its GenAI token and cache counts. It fills the `prompt`, `completion`, `environment`, `appVersion`, `userId`, `sessionId`, `deviceId` and `sdkVersion` columns from the matching `evalkit.*` attribute, such as `evalkit.prompt` or `evalkit.session_id`. The TypeScript SDK uses the same convention. To make your own OpenTelemetry span filterable, set those attributes on it.

Token counts are read from the current and the deprecated semantic-convention names, `gen_ai.usage.input_tokens` or `gen_ai.usage.prompt_tokens`. Cache counts are read from `gen_ai.usage.cache_read_tokens`, `gen_ai.usage.cache_read.input_tokens` or `gen_ai.usage.cached_tokens`.

Providers disagree on whether cached tokens are part of the input count. When the input count is smaller than the cache counts, EvalKit treats it as excluding them and adds them in. This keeps the cost breakdown comparable across providers.

Some spans look like an LLM call, because they have `gen_ai.*` attributes, but have neither `evalkit.span_type` nor `evalkit.sdk_version`. EvalKit treats such a span as a second copy of a call it already reported. It files the span as `function_call` and drops its token and cache counts, so they are not counted twice.

Set `EVALKIT_COUNT_FOREIGN_LLM=1` when the other instrumentor is the only one that reports the call. Only those two attributes exempt a span. An `evalkit.user_id` alone does not.

## Streaming latency (time to first token)

When you stream a response, for example with `stream=True`, the span records `gen_ai.server.time_to_first_token_ms`. This is the time to first token (TTFT), as an integer number of milliseconds. You do not need to turn it on.

All four EvalKit SDKs follow the same four rules, so the number is comparable across languages:

1. The clock starts before the request is sent, not at the first chunk. It covers span setup, connection and queueing, because the user waits through all of them.
2. Only generated text stops the clock. That is a content delta, or a thinking or reasoning delta from an extended-thinking model. Reasoning text is recorded separately as `gen_ai.response.thinking`, not as the completion.
3. Tool-argument deltas do not stop the clock. A response that is only a tool call has no first token, so the attribute is absent. It is not zero.
4. TTFT is not recorded when a stream fails, so a truncated stream cannot skew the percentiles.

The Python SDK departs from these rules in a few places:

- An OpenAI refusal delta counts as generated text.
- The OpenAI-format tracer behind OpenAI, Groq and LiteLLM reads only content and refusal deltas. A reasoning delta does not stop its clock.
- Ollama thinking text does not stop the clock.
- A Bedrock stream that reports an error event keeps its TTFT, although the span has status `ERROR`.

TTFT is recorded for these streams:

- OpenAI Chat Completions, sync and async, whether patched automatically or with `patch_openai_client` and `patch_async_openai_client`
- Anthropic `messages.create(stream=True)`, sync and async, on Vertex too
- Bedrock `converse_stream` and `invoke_model_with_response_stream`, with `boto3` and `aiobotocore`
- OpenAI Responses `responses.create(stream=True)` and `responses.stream()`, sync and async
- Google GenAI `generate_content_stream`, sync and async
- Google AI (`google.generativeai`) streams
- Vertex AI `GenerativeModel.generate_content(stream=True)`, once the model is patched
- Cohere `chat_stream`, Mistral, Groq, LiteLLM and Ollama

TTFT is not recorded for Anthropic's `messages.stream()` helper.

A stream that fails partway is recorded with status `ERROR` and the provider's error message. The span keeps the partial completion and any usage the provider had already reported. Those tokens were billed whether or not the stream finished, and the partial text is often the only clue to why it stopped.

A caller that stops reading early has not failed. Its span stays `OK` and keeps its TTFT.

## Streaming HTTP response bodies

EvalKit records outgoing HTTP calls with their bodies, streamed responses included. Reading a streamed body would consume it before your code sees it. So the tracer tees the stream: each chunk you read is copied into a capped buffer on its way to you, byte for byte.

The body is not known when the headers arrive, so the span is emitted when the stream ends, not when the response is returned. The first of these events ends the stream, and the span is emitted only once:

- the iterator is exhausted
- the response is closed or released
- the response is garbage collected
- `evalkit.flush()` runs

`flush()` is registered to run at exit. A response you never read still produces a span.

The span waits because the trace store is append-only, and a span that has been written cannot be updated. Sending the span first and the body later would write a second row for the same call. The call's cost would then be counted twice, permanently.

The body is recorded as `http.response.body`. Each library is teed at one point that every other way of reading the body goes through, so it does not matter how you read it:

| Library | Teed at | Also covers |
| --- | --- | --- |
| `requests` | `iter_content` | `.text`, `.content`, `.json()`, `iter_lines` |
| `httpx` | `iter_bytes` / `aiter_bytes` | `read`, `aread`, `iter_text`, `iter_lines`, `aiter_*` |
| `aiohttp` | a proxy over `resp.content` | `read()`, `text()`, `json()`, `iter_chunked`, `iter_any`, `async for` |

Teeing applies to a `requests` call made with `stream=True`, to an `httpx` response whose body is still unread when it is returned, and to every `aiohttp` response. It needs `capture_stream_bodies` turned on and `max_body_bytes` above 0.

A streamed call gets three timings, because how long it took and how soon it answered are separate questions:

- `latency_ms` is the whole call, from the first byte of the request to the last byte of the body.
- `http.server.time_to_headers_ms` is the time until the server sent its response headers.
- `http.server.time_to_first_byte_ms` is the time until the first body byte. It is the HTTP counterpart of TTFT.

These attributes show when a capture is partial:

- `http.response.streamed`: the body was read in pieces, not in one go.
- `http.response.stream.complete`: the stream ran to the end. `false` means the response was closed, abandoned or still open at flush, so the body is only a prefix.
- `http.response.stream.chunks`: the number of chunks that arrived, counted past the buffer cap too.
- `http.response.body.bytes`: the full size, which can be larger than the captured body.
- `http.response.body.truncated`: the buffer reached `max_body_bytes`, and the rest was dropped.

Each buffer holds at most `max_body_bytes`, and EvalKit tracks at most 1024 open streams. If an application leaks responses faster than that, the oldest stream's span is emitted early. It is not dropped.

To emit the span as soon as the headers arrive, with no body for streamed responses, turn this off:

```python
evalkit.init(subscription_key="tk_live_...", capture_stream_bodies=False)
# or
export EVALKIT_CAPTURE_STREAM_BODIES=false
```

## Request and response headers

HTTP and web-framework spans record request and response headers in `http.request.headers` and `http.response.headers`. Credential headers keep their names, but their values are recorded as `***`. These include `Authorization`, `Cookie`, `x-api-key`, `x-subscription-key` and the rest of the list in [Secrets are masked before export](#secrets-are-masked-before-export). You can see what was sent, and the key never leaves your process. All other headers, `traceparent` included, are recorded as sent.

Headers count as content, so `capture_content=False` removes them along with every other payload. A `mask` callback also receives them, and it can rewrite them.

To record credential headers in full, for example to debug a 401 from the trace alone, turn on `capture_secrets`:

```python
evalkit.init(subscription_key="tk_live_...", capture_secrets=True)
# or
export EVALKIT_CAPTURE_SECRETS=1
```

The Django middleware leaves some headers out even with `capture_secrets=True`. It never records the request headers `Authorization`, `Cookie`, `X-Api-Key`, `X-Auth-Token`, `Proxy-Authorization`, `X-Secret`, `Token`, `Password` and `X-Subscription-Key`. It never records the response headers `Set-Cookie`, `Authorization`, `X-Api-Key` and `X-Subscription-Key`.

## Web frameworks

Add the middleware for your framework:

```python
# FastAPI / Starlette
from evalkit import EvalKitMiddleware
app.add_middleware(EvalKitMiddleware)

# Flask
evalkit.instrument_flask(app)

# Django: add to MIDDLEWARE
"evalkit.EvalKitDjangoMiddleware"
```

Each middleware records one `http_call` span per request, named after the method and the route template the request matched, such as `GET /orders/{order_id}` (`GET /orders/<int:order_id>` in Flask and Django), with the template in `http.route`. A request that matched no route keeps its path. It continues an incoming `traceparent` header, read by the W3C Trace Context rules: lowercase hex only, an all-zero id is ignored, and a later version with more fields after the flags is still joined. It also adds `X-Trace-Id` and `traceparent` headers to the response. The request's trace id stops being the ambient one when the request ends, so a span recorded later on the same worker thread, outside any request, starts a trace of its own.

The request and response bodies are kept up to `max_body_bytes` (64 KiB by default), and never by reading ahead of your app:

- The FastAPI, Starlette and Litestar middleware copy the request body from the messages your app receives, as it receives them, and the response body from the chunks it sends, as a list with a running length that stops at the limit. A body that was cut has `http.request.body.truncated` (or `http.response.body.truncated`) and `.bytes`, its full size.
- Flask and Django read the request body only when its `Content-Length` is under the limit. A streamed Flask response is never read to record it.
- The span of a streamed response ends after its last chunk is sent, so its latency covers the stream.
- Uploads (`multipart/*`, `application/octet-stream`, images, audio, video, archives and PDFs) are not kept, nor are `text/event-stream` responses and compressed responses.

When the app raises, the span records the exception (see [Errors](#errors)): FastAPI and Starlette the one that propagated, Flask the exception its teardown is handed, Django the one its `process_exception` hook receives, Litestar the one its `after_exception` hooks are handed.

By default a request's span is an error for every 4xx and 5xx answer, with the exception the server answered with, also when a view raised what the framework answers with a status, such as `HTTPException(401)` or Django's `Http404` and `PermissionDenied`. A response that breaks off after it started is an error too. `server_error_status_codes` changes which answers count. `["500-599"]` follows OpenTelemetry's HTTP conventions, where a 4xx (a scanner probing `/.env`, an expired token, a body that fails validation) is the caller's mistake: the span keeps `http.status_code`, has status `OK` and records no exception, which suits a public API that bots probe; `[429, "500-599"]` also counts the 429s your app answers. Outgoing HTTP calls are not affected: a 4xx they get back is an error.

Health and readiness probes (`/health`, `/healthz`, `/health/live`, `/readyz`, `/livez`, matched by whole path segment, so `/healthcare` is recorded, and never under a record, so `/datasets/<id>/health` is the app's own route and is recorded) reach the app untraced through every middleware: no request span, no response headers, and nothing the handler records while it answers, such as a database ping, a traced function or a log line. Work the handler starts that runs on after the response, such as a background task or a thread, is traced as usual. `trace_health_checks=True` traces probes like any request, and `ignore_routes` leaves out more routes the same way. See [Keeping things out of traces](#keeping-things-out-of-traces).

- `EvalKitStarletteMiddleware` is the same class as `EvalKitMiddleware`, exported under a Starlette name.
- For Litestar, pass the middleware when you create the app: `Litestar(route_handlers=[...], middleware=[create_litestar_middleware()])`.
- `instrument_flask(app)` needs `init()` to have run first. It raises `RuntimeError` otherwise.
- Until `init()` runs, the FastAPI middleware passes requests through untraced. It traces HTTP requests only, so WebSocket and lifespan events pass through as well.
- The Django, FastAPI and Starlette middleware can fill in the user id. See [Identity](#identity).

## Voice bots: Pipecat and LiveKit Agents

A voice bot built on Pipecat or LiveKit Agents reports each turn's timing with one call. The call becomes a `voice.session` trace, and each bot turn a `voice.turn` span of type `agent`, with real start and end times: from when the bot heard the user start to speak to when it stopped speaking its reply. Turns are counted from the first user utterance, starting at 0, so bot speech before it, such as a greeting, belongs to no turn. When the user talks over the reply, the turn ends when the bot falls silent, and the next turn has already started.

### Pipecat

Add the observer to the pipeline's worker (`PipelineTask` before Pipecat 1.3) before it runs. The STT, LLM and TTS timings come from Pipecat's metrics, so build the worker with `enable_metrics=True`:

```python
import evalkit
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.runner.utils import parse_telephony_websocket
from pipecat.workers.runner import WorkerRunner

evalkit.init(subscription_key="tk_live_...", service_name="booking-bot")

@app.websocket("/ws")
async def media_stream(websocket: WebSocket):
    await websocket.accept()
    transport_type, call_data = await parse_telephony_websocket(websocket)
    ...
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True))
    evalkit.instrument_pipecat(worker, websocket=websocket, call_data=call_data)
    runner = WorkerRunner()
    await runner.add_workers(worker)
    await runner.run()
```

`instrument_pipecat` returns the observer, or `None` with a warning when the worker cannot take one. To pass it when you build the worker, use `PipelineWorker(pipeline, observers=[evalkit.pipecat_observer(websocket=websocket)])`. Use one observer per call.

### LiveKit Agents

Instrument the session before you start it:

```python
import evalkit

async def entrypoint(ctx: JobContext):
    session = AgentSession(stt=..., llm=..., tts=..., vad=...)
    evalkit.instrument_livekit_agents(session)
    await session.start(agent=Assistant(), room=ctx.room)
```

The timings come from the messages the session adds to the conversation (`ChatMessage.metrics`, LiveKit Agents 1.4 and later). On earlier versions they come from `metrics_collected` and the user and agent state changes. On 1.4 and later EvalKit does not listen to `metrics_collected`, which is deprecated there and logs a warning for each listener.

### What each turn records

| Attribute | Meaning | Pipecat | LiveKit Agents |
|---|---|---|---|
| `evalkit.voice.v1.turn.index` | the turn number, from the first user utterance | | |
| `evalkit.voice.v1.user.speech_end_ms` | when the bot decided the user had stopped, in ms from the start of its session | `UserStoppedSpeakingFrame` | end of speech plus `end_of_turn_delay` |
| `evalkit.voice.v1.eou.delay_ms` | end-of-utterance delay: from the end of the user's speech to that decision | VAD `stop_secs` back from `VADUserStoppedSpeakingFrame`, to the decision | `end_of_turn_delay` |
| `evalkit.voice.v1.stt.duration_ms` | speech-to-text time: from the end of speech to the final transcript | the STT service's TTFB | `transcription_delay` |
| `evalkit.voice.v1.llm.ttft_ms` | the model's time to first token | the LLM service's TTFB | `llm_node_ttft` |
| `evalkit.voice.v1.tts.ttfb_ms` | text-to-speech time to first byte | the TTS service's TTFB | `tts_node_ttfb` |
| `evalkit.voice.v1.interrupted` | whether the user cut the reply off, as the bot saw it | the user started speaking while the bot spoke | the reply's `interrupted` flag |
| `evalkit.voice.v1.transcript.user` | the bot's speech-to-text of what it heard | `TranscriptionFrame` | the user's message |
| `evalkit.voice.v1.transcript.bot` | the text the bot spoke | `TTSTextFrame` | the reply's message |
| `evalkit.voice.v1.session` and `session.id` | the test call's session token, when there is one | | |

Each figure is the first one in the turn: a later sentence's speech synthesis, or the model call after a tool call, does not replace it. A figure the framework did not measure is left out:

- Pipecat reports STT, LLM and TTS timings only with `enable_metrics=True`. EvalKit logs this once, at the end of a call that had none.
- The end-of-utterance delay needs a Pipecat VAD frame that says how much silence it waited for (`stop_secs`, Pipecat 1.0 and later). A pipeline without a local VAD, which leaves turn detection to its speech-to-text service, has none.
- Speech-to-speech models (OpenAI Realtime, Gemini Live) have no separate STT or TTS step, so those figures are left out on both frameworks.
- LiveKit Agents leaves out the end-of-utterance and transcription figures for a turn whose voice activity detection it found unreliable.

The transcripts are content. `capture_content=False` drops them, along with the span's prompt and completion, which hold the same text, and a `mask` sees them. See [Content capture and masking](#content-capture-and-masking).

### The test call's session

A Simulate test call carries a session token, `<agentId or sdk>:<runId>:<scenarioId>:<callIndex>` (`sdk` for a run started without `--agent`). A bot that puts it on its spans as `session.id` joins the test call's session, and its turns line up with the caller's by session and time. The token travels in three places, and the integrations look for it there:

- the WebSocket URL's query parameter `evalkit_session` (`query_param=` when the target named another one);
- the Twilio Media Streams `start` message, as `start.customParameters.evalkit_session`; Pipecat's `parse_telephony_websocket` reads that message, so pass its `call_data`, or the `websocket` it read;
- the raw-PCM `start` message, `{"type": "start", "session": "<token>", ...}`. Pass the transport's `serializer` and the observer reads the token from the `start` message the transport hands it.

`session_id=` on either integration sets the token directly. With LiveKit Agents, EvalKit also reads the `evalkit.session` attribute of the participant you pass as `participant=`, or of the one the session is linked to. Test calls do not join LiveKit rooms yet; the attribute is reserved for when they do.

For a bot that reads the start message itself, these helpers return the token, or `None`:

```python
token = (
    evalkit.voice_session_from_url(websocket.query_params)   # or a URL or a query string
    or evalkit.voice_session_from_twilio_start(message)      # text, bytes or parsed
    or evalkit.voice_session_from_pcm16_start(message)
)
evalkit.voice_session_from_start_message(message)           # either format's start message
evalkit.voice_session_from_livekit_participant(participant)
```

`evalkit.set_voice_session(token)` makes the token the call's session: every span recorded from there on in that task (the LLM calls, the HTTP calls) gets `session.id`, and the voice spans also get `evalkit.voice.v1.session`. Like `set_user`, it is scoped to the asyncio task and inherited by the tasks started after it, so call it before the pipeline or session starts. It returns a handle for `evalkit.clear_voice_session(handle)`. A value that cannot be a token (empty, over 512 characters, or with control characters) is ignored.

If the bot also enables Pipecat's own OpenTelemetry tracing, pass the token as `PipelineWorker(..., conversation_id=token)`: Pipecat puts it on its conversation and turn spans as `conversation.id`, which EvalKit reads as the session too.

### Why the frameworks' events, not their OpenTelemetry spans

Both frameworks have OpenTelemetry tracing, and EvalKit receives OpenTelemetry spans, but neither framework's spans give the turn the test caller measures:

- Pipecat's tracing is off unless the worker is built with `enable_tracing=True`. Its first `turn` span starts when the pipeline starts, a turn ends 2.5 seconds after the bot stops speaking unless the user speaks first, and the turn's transcripts and timings are on separate STT, LLM and TTS spans.
- LiveKit Agents splits a turn into a `user_turn` and an `agent_turn` span, and has renamed span attributes between minor versions. With LiveKit Cloud observability on, its spans reach EvalKit only if `evalkit.init()` ran before `livekit.agents` was imported; otherwise LiveKit gives them a tracer provider of its own.

The observer frames and session events the integrations use carry the times directly and have kept their names across versions.

## Testing your voice bot

`evalkit voice-test` tests a voice bot the way a caller would. It calls the bot over its WebSocket, plays a caller, records both sides, and measures each call from the recording. A caller with a goal talks to the bot until the goal is met or it gives up, answering what the bot actually says; a caller with lines says exactly those lines. The calls are then reported to SyntropyLabs, where the voice evaluators score them. The calls start in your process, so a bot on `localhost` or on a private network can be tested, on your machine or in CI.

Voice test runs are set up for each organization with SyntropyLabs: talk to us at https://syntropylabs.ai/contact. A run from an organization whose plan does not include them is refused with a 403, before any call is placed, and the command prints the API's message and exits with `2`. `evalkit voice-test check` and the reference bot (`evalkit voice-test refbot`) need no account.

```bash
pip install "syntropylabs-evalkit[voice]"     # adds numpy, websockets, webrtcvad and PyYAML
```

The `voice` extra is needed only for voice tests. `import evalkit` never loads it.

### Run a test

Check first that the bot is reachable and speaks the format. `check` needs no key and sends nothing to SyntropyLabs. It says one recorded line, "Hello, can you hear me?", so a bot that detects speech with a neural detector such as Silero hears it as speech:

```bash
evalkit voice-test check --url ws://localhost:8765/ws --format pcm16 --sample-rate 16000
```

Then run it. The quickest way is to say what your bot does: SyntropyLabs writes the callers, each with a goal, and nothing needs saving first. The run needs only your subscription key:

```bash
evalkit voice-test run --url ws://localhost:8765/ws --format pcm16 --sample-rate 16000 \
    --about "A refund desk for an online shop: it finds orders, refunds duplicate charges and explains the 30-day return policy." \
    --callers 5 --header "Authorization=Bearer $BOT_TOKEN"
```

For exact control, write the callers in a file. `init` writes a starter file (below) to edit into your bot's:

```bash
evalkit voice-test init                      # writes voice-tests.yaml
evalkit voice-test run --url ws://localhost:8765/ws --format pcm16 --sample-rate 16000 \
    --scenarios voice-tests.yaml --header "Authorization=Bearer $BOT_TOKEN"
```

A scenario set saved in the console runs the same way, with `--scenario-set <scenarioSetId>`. A run takes exactly one of `--about` (or `--about-file FILE`), `--scenarios` and `--scenario-set`.

A run takes these steps:

1. It creates the run with your subscription key, sending what your bot does (or the file's scenarios, or the set's id). SyntropyLabs answers with the plan: one call per scenario and repeat, each with its own session token, and the lines known before the call (a scripted caller's lines, a caller's opening) as speech synthesized on our side (see [The caller's voice](#the-callers-voice)). The run keeps the scenarios, so the console shows them.
2. It downloads each line's audio once and checks it against the plan's sha256. Clips are cached by hash, in `~/.cache/evalkit/voicetest/audio` (`$XDG_CACHE_HOME/evalkit/voicetest/audio` when that is set, or `EVALKIT_VOICETEST_CACHE`, or `--cache-dir`), so a later run reuses them.
3. It places the calls, at most as many at once as the plan allows. Each call carries its session token (see [The test call's session](#the-test-calls-session)), so the bot's own spans join the call's session. A caller with a goal asks SyntropyLabs for each next line during the call ([How a caller with a goal talks](#how-a-caller-with-a-goal-talks)).
4. It analyses each call, uploads the recording through a short-lived signed URL (unless `--timing-only`), sends the call's `voice.call` trace, and posts the call's result.
5. Once every call is reported, it completes the run and waits for the evaluators' verdict.

A scenario set's goal-based scenarios are played as callers with a goal, and its scripted ones as written.

### The scenarios file

`--scenarios FILE` takes YAML (`.yaml` or `.yml`, read with PyYAML from the `voice` extra) or JSON (`.json`, which needs nothing more). This is the file `evalkit voice-test init` writes (`init voice-tests.json` writes the same as JSON, and `--force` overwrites a file that exists): a refund desk, three calls, two with a goal (the first cuts in on the bot) and one with exact lines.

```yaml
# voice-tests.yaml: callers for `evalkit voice-test run --scenarios voice-tests.yaml`
#
# Each scenario is one call. A caller with a goal talks to your bot until the goal is met or it gives
# up, answering what your bot actually says. A caller with lines says exactly those lines.
# Without a file, `evalkit voice-test run --about "what your bot does"` writes the callers for you.
# Limits: 50 scenarios; a goal of 1,000 characters; 20 turns a call; 40 lines, 500 characters each.
scenarios:
  - name: Refund for a duplicate charge
    goal: Get the second charge on order 4471 refunded and find out when the money arrives
    persona: IMPATIENT
    facts:
      order_number: "4471"
    successCriteria:
      - The agent refunds the second charge
      - The agent says when the refund will arrive
    interrupt: { turn: 1, afterBotMs: 1500 }
  - name: Refund outside the return window
    goal: Get money back for headphones bought two months ago that stopped working last week
    persona: NOVICE
    successCriteria:
      - The agent explains the 30-day return policy
      - The agent offers store credit or a repair
  - name: Opening hours, exact lines
    lines:
      - Hi, what are your opening hours on Saturday?
      - Thanks, that's all.
```

Each scenario is one call (times `--repeats`). It has a `goal` or `lines`, never both. A caller with a goal:

| Field | Meaning |
|---|---|
| `name` | The scenario's name, as the console and the summary show it. At most 200 characters. |
| `goal` | What the caller wants, 1 to 1,000 characters. The caller talks to the bot until the goal is met or it would give up. |
| `persona` | How the caller behaves: `EXPERT`, `NOVICE`, `ADVERSARIAL`, `VAGUE`, `CONTEXT_SWITCHER` or `IMPATIENT` (in any case), or a description of up to 500 characters. Without one, a realistic, moderately patient caller. |
| `facts` | What the caller knows and keeps back until the bot asks: up to 12, each `name: "value"` or `name: {value, revealWhen}` (500 characters each). Quote a number such as an order number. |
| `opening` | The caller's first line, up to 500 characters. Without one, the caller's model writes it from the persona and the goal. |
| `successCriteria` | What a correct call achieves: a string or up to 20 (500 characters each). Voice Task Success judges the conversation against them and the goal. |
| `maxTurns` | Caller lines after the opening, 1 to 20 (8 by default, or `--max-turns`). The caller ends earlier when it is done. |
| `interrupt` | `{turn: N, afterBotMs: M}`: before caller line N (1 to `maxTurns`), the caller cuts into the bot's answer M ms into it (0 to 30,000), with a short line written the turn before. Scored like a planned interruption, including when the bot finishes first. |

A caller with lines:

| Field | Meaning |
|---|---|
| `name` | As above. |
| `lines` | What the caller says, in order: 1 to 40 lines. A line is its text, or a mapping with `text` and the fields below. At most 500 characters a line. |
| `wait` | When the caller says the line. Without one, the caller waits for the bot to finish (`{rule: bot_done, silenceMs: 700, maxMs: 15000}`: 700 ms of silence after bot speech, giving up after 15 s), and the first line follows `--first-speaker`. `{rule: bot_done, silenceMs, maxMs, startWithinMs}` sets other limits (`silenceMs` 0 to 10,000; `maxMs` 1,000 to 60,000; `startWithinMs`: speak anyway when no bot speech has started by then). `{rule: fixed, ms}` speaks `ms` after the previous line (0 to 60,000). |
| `interruptAfterBotMs` | A planned interruption: the caller cuts in this many ms after the bot starts its answer, while the bot is still speaking (0 to 30,000, and less than the wait's `maxMs`). The line's wait is `bot_done` without `startWithinMs`, or none. The voice evaluators then score how fast the bot stopped. If the bot finishes its answer before that point, the caller says the line once the bot has been quiet for the wait's `silenceMs`, as a normal turn, and the interruption is left out of the score. |
| `successCriteria` | What a correct call achieves: a string or a list of up to 20 (500 characters each). Stored with the run and shown in the console. |

At most 50 scenarios a file, and 50 calls a run (scenarios times repeats). The same limits are checked before anything is sent, and a mistake names the file, the scenario and the field: `voice-tests.yaml: scenarios[0] ("Refund for a duplicate charge"): interrupt.turn must be a caller line from 1 to maxTurns (8), not 9`. Unknown fields are refused. snake_case spellings are accepted too (`success_criteria`, `max_turns`, `after_bot_ms`, `reveal_when`, `interrupt_after_bot_ms`, `silence_ms`, `max_ms`, `start_within_ms`, `mode` for `rule`), and the file may be a bare list of scenarios. In YAML, quote a line that is only `Yes` or `No` (YAML reads it as true or false) or that holds `: `.

### How a caller with a goal talks

A caller with a goal says its opening, then, once the bot's answer is over (700 ms of quiet), sends that answer's audio to SyntropyLabs. The caller's model hears it, writes down what the bot said, and decides the next line as the persona would, with the goal and the facts; the line comes back spoken, and the caller says it. While it waits it sends silence. This goes on until the model says the caller is done (with an optional last line), or the caller reaches `maxTurns`, the call's time limit, or the bot hangs up. After the last line the bot's answer is still sent, after the hang-up, so the conversation ends with what the bot last said.

- **The bot is measured as before.** Every figure is the bot's, from the recording. The caller's own deciding time runs from the end of the bot's answer to its next line: it is not response delay, not silence and not the bot's fault. The summary reports it under the caller's health.
- **The bot talking on.** If the bot speaks again while the line is being decided, the caller waits for it to finish, and when it said 1,000 ms or more, drops the line and asks once more with the longer audio.
- **A cut-in.** The request after a line that cut into the bot's answer sends the bot's audio from the end of the caller's line before the cut-in, with the point the cut-in began (`cutInAtMs`), so SyntropyLabs hears the answer that was cut as well as the reply to the cut-in, and keeps both in the conversation.
- **The conversation** is kept on the call: each turn's `heard` text and the caller's lines, in the scorecard's `call.transcript`. Voice Task Success judges it against the goal and the success criteria.
- **When a line cannot be had.** A rate limit or an overloaded model is asked again after its `Retry-After` while the call's time lasts. Any other refusal (a key the provider refused, for one) ends the call at once with the error `caller_turn_failed` in the provider's words, and the run exits with `2`: the testing side failed, which says nothing about your bot.

### The caller's model

The model that hears the bot and decides each line must take audio (any Gemini chat model, or one the model catalog marks for audio input). It is taken in this order:

1. **Your own key, sent with the run.** `--caller-provider` (default `google`), `--caller-model` (default: the API's, `gemini-3.8-flash` on google) and `--caller-key-env`: the key is read from the environment, from `GOOGLE_API_KEY`, then `GEMINI_API_KEY`, for google, `<PROVIDER>_API_KEY` for another provider, or the variable `--caller-key-env` names. Any of these flags sends `caller` with the run. The key is used for this run only: SyntropyLabs keeps it nowhere, so the SDK sends it again with each turn, and it is kept out of everything the SDK prints and writes. There is no option that takes the key itself.
2. **Your organization's connection** for that provider, when a `--caller-*` flag names the provider and no key is in the environment.
3. **Your organization's own audio-capable model**, with no `--caller-*` flag: a model configuration saved for audio, else its Google AI Studio connection.
4. **The SyntropyLabs model**, for an organization that has no key of its own for this, where SyntropyLabs has set up model minutes for your organization and some are left this month (see https://syntropylabs.ai/contact). It also writes the callers for `--about`, speaks the caller's lines when no text-to-speech key is set, and runs Voice Task Success and, in a run whose evaluators include it, the AI listener. A run that uses it counts its calls' minutes: the line printed when the run starts says how many your organization has left once the run's budget is set aside, and the closing summary how many the run used.

With none of them, the API refuses the run naming the fixes. A `GOOGLE_API_KEY` in the environment is not sent on its own: pass `--caller-provider google` (or another `--caller-*` flag) to use it.

```bash
export GOOGLE_API_KEY=...              # from your CI's secret store
evalkit voice-test run --url wss://bot.example.com/ws --format twilio \
    --scenarios voice-tests.yaml --caller-provider google
```

### The caller's voice

The caller's lines are synthesized on our side, with a text-to-speech key of yours. It comes from one of three places, and a key sent with the run comes first:

- **Your organization's settings in the console:** a provider connection, and a Text-to-Speech model under Models. `--voice PROVIDER:MODEL:VOICE` names the voice and uses your connection for that provider; with neither flag, your Text-to-Speech model and its voice are used.
- **Your organization's Google AI Studio connection**, with no voice flag and no Text-to-Speech model: Gemini's speech model, `gemini-3.8-flash-tts` with the voice `Kore`, on that connection's key. It is the connection the caller's model and the AI listener fall back to as well.
- **Your own key, sent with the run:** for CI where nothing is stored in the console. `--tts-provider` names the provider and the key is read from the environment, from the variable the provider's own SDK reads:

  ```bash
  export OPENAI_API_KEY=...             # from your CI's secret store
  evalkit voice-test run --url wss://bot.example.com/ws --format twilio \
      --scenarios voice-tests.yaml --tts-provider openai
  ```

  | `--tts-provider` | Key variable |
  |---|---|
  | `openai` | `OPENAI_API_KEY` |
  | `google` (or `gemini`) | `GOOGLE_API_KEY`, then `GEMINI_API_KEY` |
  | `elevenlabs` | `ELEVENLABS_API_KEY` |
  | `cartesia` | `CARTESIA_API_KEY` |
  | any other | `<PROVIDER>_API_KEY` |

  `--tts-model` and `--tts-voice` name the model and the voice; left out, the API takes them from your project's Text-to-Speech model on that provider, else its own default for the provider (`openai`: `tts-1`, `alloy`; `google`: `gemini-3.8-flash-tts`, `Kore`), and otherwise refuses the run asking for them. `--tts-key-env NAME` reads the key from another variable. The key is never taken on the command line, where the shell's history would keep it: there is no option for it, and an option given by mistake is reported without its value. It goes to the SyntropyLabs API over TLS in the run's create request, is used to synthesize that run's lines, and is not stored, logged or returned; the SDK keeps it out of everything it prints and writes. When the variable is not set, the command says so and sends no key, and your organization's stored key for the provider is used.

With none of these, the SyntropyLabs model speaks the lines, where SyntropyLabs has set up model minutes for your organization; otherwise the API refuses the run with a 400 that names the ways to fix it, and the command prints that message and exits with `2`. Synthesized lines are cached by voice and text, so a line already made is not synthesized again.

| Option | Meaning |
|---|---|
| `--url` | The bot's `ws://` or `wss://` URL. |
| `--format` | `twilio` (Twilio Media Streams messages, 8 kHz mu-law) or `pcm16` (raw 16-bit PCM in binary frames). |
| `--sample-rate` | `pcm16` only: `8000`, `16000` (the default) or `24000`. |
| `--header K=V` | A handshake header for the bot, repeatable, up to 10. |
| `--about TEXT`, `--about-file FILE` | What your bot does, in a few sentences: SyntropyLabs writes the callers, each with a goal. |
| `--callers N` | With `--about`: how many callers to write, 1 to 20 (5 by default). |
| `--scenarios FILE` | The scenarios to play, from a YAML or JSON file ([The scenarios file](#the-scenarios-file)). |
| `--scenario-set`, `--scenario` | A scenario set saved in the console, and optionally only some of its scenarios (repeatable). |
| `--max-turns N` | Caller lines after the opening of each caller with a goal that sets none, 1 to 20 (8 by default). With `--about` or `--scenarios`. |
| `--caller-provider`, `--caller-model`, `--caller-key-env` | The caller's model with your own key, read from the environment ([The caller's model](#the-callers-model)). |
| `--repeats` | Calls per scenario (1 by default). |
| `--agent` | Score the run under a registered agent. |
| `--name` | The run's name. The default is `voice test <time>`. |
| `--voice PROVIDER:MODEL:VOICE` | The caller's voice, for example `openai:tts-1:alloy`, synthesized with your organization's connection for the provider. The default is your organization's Text-to-Speech model. |
| `--tts-provider`, `--tts-model`, `--tts-voice`, `--tts-key-env` | The caller's voice with your own provider key, read from the environment; the model and voice are optional ([The caller's voice](#the-callers-voice)). |
| `--timing-only` | Upload no audio. Only the timings and the scorecards are sent. |
| `--first-speaker` | Who opens each call, which sets how long the caller waits before its first line. `auto` (the API's default) hears out a greeting that starts within 3 s and otherwise speaks at 3 s; `bot` waits for the greeting however late it starts; with either, the caller speaks 15 s after the call opens if the greeting has not ended by then. `caller` speaks at once. Use `caller` for a bot that waits to be spoken to, so no call starts with silence. |
| `--out DIR` | Keep each call's recording, events and scorecard under `DIR/<runId>/call-NNN/`, and the run's summary in `DIR/<runId>/run.json`. Without it, they are deleted when the run ends. |
| `--json` | Print one JSON object instead of the summary. |
| `--key`, `--api-url` | The subscription key and API base. They are resolved like `evalkit eval`'s: `EVALKIT_API_KEY`, then `EVALKIT_SUBSCRIPTION_KEY`, then the stored coding config; and `EVALKIT_API_URL`, then `https://api.syntropylabs.ai`. |
| `--wait-timeout` | How long to wait for the verdict after the last call, in seconds (600 by default). |
| `--session-query-param`, `--no-start` | The query parameter that carries the session token (`evalkit_session` by default), and, for `pcm16`, not sending the `start` message. |

The bot's headers and the URL's query are sent to the bot only. SyntropyLabs receives the URL as a label: its scheme, host and path. The subscription key goes only to the SyntropyLabs API. It never goes to the storage URLs, and it is never printed or logged.

### What it prints, and the exit code

Each call's figures are printed as it ends. They are the response delay (p50, p95 and per turn), talk-over, planned interruptions and how fast the bot stopped, the longest silence, and the caller's own health. A caller with a goal also shows how many turns it took and the start and end of its conversation, and its health includes how long it took to decide its lines. A turn where the caller itself ran late is left out of the scores, and the summary says so. After the last call come the caller's model and the SyntropyLabs model minutes the run used, the evaluators' results, Voice Task Success per call, the console link and the verdict. The minutes left this month are printed once, when the run starts, with the run's budget set aside:

```
call 0: Refund for a duplicate charge (repeat 0), 24.8 s: ok
  response delay   p50 646 ms, p95 812 ms; 4 of 4 turns answered; per turn 646 ms / 702 ms / 812 ms / 590 ms
  talk-over        none
  interruptions    1 planned; the bot stopped in p50 240 ms, p95 240 ms
  longest silence  0 ms
  conversation     3 turns after the opening
    caller: Hi, I was charged twice for order 4471 and I need the second charge back.
    bot:    I'm sorry about that. Let me look up order 4471.
    ...
    caller: Great. When will the money be back on my card?
    bot:    The refund is issued now and arrives in three to five working days.
  caller           healthy (no late frames; deciding p50 1,640 ms, max 2,210 ms)
  recording        uploaded (1.5 MB)
...
caller model: google/gemini-3.8-flash (your organization's key)
...
task success:
  call 0: 1.00 passed Met: the agent refunds the second charge; the agent says when the refund will arrive.
verdict: passed (exit 0)
```

| Exit code | Meaning |
|---|---|
| `0` | The run passed. |
| `1` | The run failed: the evaluators' `passed` is false. |
| `2` | A setup or network failure: a bad option, a scenarios file that breaks a limit, a missing key or extra, a run the API refused to create (its reason is printed), a result that could not be sent, caller audio that could not be fetched or did not match its sha256, a caller with a goal whose next line could not be had (`caller_turn_failed`), or a verdict that could not be read in time. |
| `130` | The run was interrupted. |

A call that fails does not stop the run. If the bot refuses the connection, hangs up before the script ends, or the call runs past the plan's `maxCallMs`, the call is reported with an `error` and the run goes on to the next call. `--json` prints `runId`, `consoleUrl`, `passed`, `verdict`, `exitCode`, `interrupted`, `problems`, `caller` and `platformMinutesLeft` (as the run's plan counted them, at the start), `calls` (each with its `error`, `mode`, `figures`, `turnsTaken`, `transcript` and `recording`) and `run` (the API's own summary). Calls to the SyntropyLabs API that fail on the network or with a 5xx are retried with backoff. Creating the run is retried only when the server cannot have received it.

Pressing Ctrl-C once stops new calls, and the calls in progress finish. Pressing it again, or sending SIGTERM, ends those calls at once. Either way each call is reported, with what was recorded, and calls that never started are reported as `not_run`. The run is then completed, so it does not stay open.

### From Python

```python
import os
import sys
import evalkit.voicetest

result = evalkit.voicetest.run(
    "ws://localhost:8765/ws", format="pcm16", sample_rate=16000,
    about="A refund desk for an online shop: it finds orders, refunds duplicate charges "
          "and explains the 30-day return policy.",
    callers=5,
    caller={"provider": "google", "api_key": os.environ["GOOGLE_API_KEY"]},
    voice={"provider": "openai", "api_key": os.environ["OPENAI_API_KEY"]},
    headers={"Authorization": "Bearer ..."},
)
for call in result.calls:
    print(call.scenario_name, call.turns_taken, call.transcript)
print(result.verdict, result.console_url)
sys.exit(result.exit_code)
```

Exactly one of `about`, `scenarios` and `scenario_set` is required. `about` has SyntropyLabs write `callers` callers (1 to 20, 5 by default). `scenarios` takes the scenarios file's shape (callers with a `goal` or with `lines`), or the path of such a file (`evalkit.voicetest.load_scenarios(path)` reads one and raises `ScenarioError` naming the field at fault), or what `evalkit.generate_scenarios(...)` returns: scenarios written with `scripted_turns=True` play their `turns` as lines, and the others play as callers with a goal. `scenario_set="<scenarioSetId>"` plays a set saved in the console, and `scenario_ids=[...]` a subset of it (as does a list of ids in `scenarios` with `scenario_set`, as before). `max_turns` sets `maxTurns` where a caller with a goal sets none. `caller` takes `provider` (default `google`), `model` and `api_key`, all optional ([The caller's model](#the-callers-model)). `voice` takes `provider` (`model` and `voice` are optional, as with `--tts-provider`), and `api_key` to synthesize with your own key ([The caller's voice](#the-callers-voice)); without it your organization's stored key for the provider is used, and without `voice` your Text-to-Speech model. Each `CallOutcome` has `mode` (`scripted` or `dynamic`), `turns_taken` and `transcript`, and the `VoiceTestRun` has `caller` and `platform_minutes_left`.

`run()` takes its subscription key from `subscription_key=`, else from the client `evalkit.init()` made, else from `EVALKIT_API_KEY` or `EVALKIT_SUBSCRIPTION_KEY`, and its API base from `api_url=`, `EVALKIT_API_URL`, then that client's `api_url`. The `voice.call` traces go through the `evalkit.init()` client when it sends under the run's key, and otherwise through a client of the run's own, which leaves your process's tracing as it was. It raises `VoiceTestSetupError` when the run cannot start. It returns a `VoiceTestRun` with `calls` (one `CallOutcome` each), `passed`, `verdict` and `exit_code`. `run_async()` is the same for code already inside an event loop. `evalkit.voicetest.check(url, format=...)` is the `check` command.

### Local tools

These need no backend:

- `evalkit voice-test init [PATH]` writes the starter scenarios file, `voice-tests.yaml` by default (JSON for a `.json` path), and refuses to overwrite one without `--force`.
- `evalkit voice-test check` makes one short call and says one recorded line, "Hello, can you hear me?". It reports whether the bot connected, whether it answered the line and how fast, the frames it sent that the format does not define, and hints such as "try `--format twilio`". `--first-speaker` sets the wait before the line, as for `run` (`auto` by default). It exits with `0` when the bot answered with no format errors, and `1` otherwise.
- `evalkit voice-test call --script script.json --out DIR` runs one scripted call (a caller with a goal needs the run's turn endpoint, so it runs only within `run`) and writes `recording.wav` (two channels at 16 kHz: the caller as sent, the bot as heard), `events.jsonl` and `call.json`. `--analyse` also writes `scorecard.json`. A line's audio is a WAV file, the deterministic synthetic speech signal, or a plan's `audio`.
- `evalkit voice-test refbot --format pcm16 --port 19500` runs the reference bot. Its delays, talk-over and interruptions are known, and it logs the ground truth, so you can try the caller with no bot of your own.

`python -m evalkit.voicetest` takes the same commands.

## Trace your own code

Function tracing is on by default. As your modules are imported, `init()` wraps each public module-level function in your app's source tree. Each call becomes one `function_call` span with its input, output and latency.

The source tree is the directory of the file that called `init()`, or the current working directory if that file cannot be found. Methods, classes, nested functions and names that start with `_` are not wrapped. Installed packages, in `site-packages` and similar directories, are never wrapped.

```python
# Disable it
evalkit.init(..., function_tracing=False)   # or env EVALKIT_FUNCTION_TRACE=false

# Trace sibling packages outside the caller's directory
evalkit.init(..., trace_packages=["support_bot", "workers"])
```

`trace_packages` takes any importable module name, third-party packages included.

For finer control, opt in explicitly. You can trace a function, a tool, a class or a module:

```python
@evalkit.trace_function()           # → function_call span
def do_work(x):
    return x * 2

@evalkit.trace_tool()               # → tool_call span (counts toward tool metrics)
def search_web(query: str):
    return run_search(query)

@evalkit.traced                     # → every method of the class
class OrderService:
    def place(self, order): ...
    def cancel(self, id): ...

import myapp
evalkit.trace_package(myapp)        # → every function across the whole package
```

- `trace_function(name=None, attributes=None, capture_io=True, *, error_fingerprint=None)` and `trace_tool(...)` take the same arguments. `trace_tool` records a `tool_call` span, which counts toward the tool metrics. `error_fingerprint` groups this function's errors under a name of your own (see [Errors](#errors)).
- A generator or async generator function is traced across its iteration: the span starts at the first item, ends when the generator finishes, fails or is closed, and is current only while the generator runs. What you send, throw or close passes through to it.
- Every way out ends the span and is passed on unchanged, including what is not an `Exception`: a cancelled task (status `ERROR` with `evalkit.cancelled=true`), `KeyboardInterrupt` and `SystemExit` (status `OK` for `sys.exit(0)`).
- A web framework's HTTP answer with a client error status, such as a FastAPI dependency raising `HTTPException(401)`, ends the span with status `OK`, no exception and `http.response.status_code`. The answers recognised are Starlette's and FastAPI's `HTTPException`, Werkzeug's, Litestar's, and Django's `Http404`, `PermissionDenied`, `SuspiciousOperation` and `BadRequest`. With a server error status (see `server_error_status_codes`) the span is an error.
- `trace_function` records at most `function_rate_limit` spans a second for each function, 100 by default, so a function called in a hot loop costs little; set it to `0` to record every call. The calls left out are counted in `evalkit.stats()["dropped_rate_limited"]`. Tool calls are never left out.
- `traced` wraps the methods a class defines itself, but not inherited ones, and skips names that start with `__`. Span names default to `ClassName.method`, and `prefix=` replaces the class name.
- `trace_module(module)` and `trace_package(package)` return the number of functions they wrapped. They skip names that start with `_` unless you pass `include_private=True`. `trace_package` imports every submodule of the package.
- These functions look up the client when they are applied. Call `init()` before the decorated code is imported.
- With `capture_io=True`, the default, arguments and return values are recorded as JSON and cut to 4096 characters, with `…` at the end. The writer stops once it has 4096 characters, so a large argument is never serialized whole, and secrets are masked as it goes. They are stored in `function.args`, `function.kwargs` and `function.result`, or in `tool.arguments` and `tool.result` for a tool.

> A client-side tool that the model calls shows its output only if you wrap it with `trace_tool`. The SDK sees the model's request, not your function's return value. Server-side tools, such as OpenAI's `web_search`, and LangChain tools are traced automatically.

## Manual spans

```python
end, ctx = evalkit.start_span("my-operation", {"key": "value"})
try:
    ...  # your work
    end("ok")
except Exception:
    end("error")
    raise
```

`start_span(name, attributes=None, parent_ctx=None)` opens a span under the current span, or under `parent_ctx` when you pass one. It returns an `end` function and the span's context. Call `end(status)` when the work is done. The status defaults to `"OK"`. `end("ERROR", exception=exc)` records the exception as described in [Errors](#errors).

The status values the SDK defines are `"OK"`, `"ERROR"` and `"UNSET"`. `end()` sends the string exactly as you pass it.

A span from `start_span` does not become the current span. To make the spans opened inside a block its children, wrap the block in `with evalkit.with_trace(ctx):`.

`start_trace(name, attributes=None, session_id=None, device_id=None, user_id=None, agent=None)` opens a root span and makes it current until you call its `end`. It returns `(trace_id, end, ctx)`. Inside another span, it opens a child in that span's trace. Its `end` also takes the keyword arguments `status_message`, `prompt`, `completion`, `attributes` and `exception`, so the root span can show what was asked, what was answered and why it failed. The status message is cut to 2000 characters.

`start_http_trace(name, *, method, url, headers=None, request_body=None, attributes=None)` opens an `http_call` span in a new trace. Its `end(status, *, status_code=None, response_body=None, response_headers=None, exception=None, request_body=..., attributes=None)` records the response, and a request body read while the request ran.

`current_trace_id()` returns the id of the current trace. If no trace is active, it creates one.

## Keeping things out of traces

Four ways to keep part of an app out of its traces. Each leaves things out at every layer: no span, no child span, and no `traceparent` header on an outgoing call.

```python
import re
import evalkit

evalkit.init(
    subscription_key="tk_live_...",
    ignore_routes=["/metrics", "GET /internal/*", "POST /v1/webhooks/:provider", re.compile(r"^/admin/")],
    ignore_urls=["metadata.google.internal", "*.internal.example.com", "https://s3.amazonaws.com/**"],
    ignore_functions=["myapp.cache.*", "myapp.utils.slugify"],
)
```

### Incoming requests: `ignore_routes`

A request that matches is answered untraced, the way a health probe is, by the FastAPI, Starlette, Flask, Django and Litestar middleware: no request span, no `X-Trace-Id` or `traceparent` response header, and nothing its handler records while it answers, such as spans, traced functions, model calls, database queries, log lines, other OpenTelemetry instrumentations' spans and outgoing calls. Work the handler starts that runs on after the response, such as a background task, is traced as usual.

| Pattern | Matches |
| --- | --- |
| `"/metrics"` | That path |
| `"/internal/*"` | `*` is one path segment: `/internal/jobs`, not `/internal/jobs/7` |
| `"/static/**"` | `**` is any number of segments, none included: `/static`, `/static/css/site.css` |
| `"/assets/*.map"` | A `*` inside a segment matches part of it |
| `"GET /v1/orders/:id"` | A route template. `:id`, `{id}` and `<int:id>` are one segment each. It is matched against the path, and against the framework's route when that is known |
| `"GET /status"` | A leading method restricts the match to that method, in any case; `*` is any method |
| `re.compile(r"^/admin/")` | A compiled regex, searched in the path |
| `lambda info: ...` | A callable given a `RouteInfo` with `method`, `path` and `route`; a true result ignores the request |

Matching ignores a trailing slash, repeated slashes and the query string. Paths are case-sensitive and methods are not. Flask and Litestar have matched the route before the middleware decides, so a pattern can also be written in their template syntax, such as `/reports/<int:report_id>`. FastAPI, Starlette and Django match it later, so for them `info.route` is worked out only when a callable reads it. A callable that raises is read as not matching, with one warning.

### Outgoing calls: `ignore_urls`

A matching call made with requests, httpx (sync and async) or aiohttp records no span and sends no `traceparent`. So does urllib3 used directly, through the OpenTelemetry urllib3 instrumentation the SDK registers.

| Pattern | Matches |
| --- | --- |
| `"api.stripe.com"` | Every call to that host, whatever the scheme, port and path |
| `"*.internal.example.com"` | `*` is one host label, so `jobs.internal.example.com`; `**` is any number of labels |
| `"localhost:9000"` | That host on that port. Without a port, any port matches |
| `"https://s3.amazonaws.com/bucket/**"` | Scheme, host and path. The path follows the rules for routes |
| `"/v1/telemetry/**"` | That path on any host |
| `re.compile(r"[?&]nocache=1")` | A compiled regex, searched in the full URL |
| `lambda info: ...` | A callable given a `UrlInfo` with `method`, `url`, `host` and `path` |

Schemes and hosts are matched in any case. When your app runs an OpenTelemetry setup of its own, its HTTP client spans for a matching call are left out of what EvalKit exports; the headers its instrumentations send are its own.

### Functions: `ignore_functions`

Qualified names, `module.qualname`, that function tracing (`function_tracing`, `trace_packages`, `trace_module`) leaves unwrapped. `"myapp.cache.*"` is every function of `myapp.cache`, `"myapp.cache.**"` everything under it, classes and submodules included, and `"myapp.utils.slugify"` one function. A compiled regex searched in the name, or a callable given the name, also works.

An explicit `@evalkit.trace_function()` or `@evalkit.trace_tool()` traces a function whatever function tracing does, unless the function matches `ignore_functions`: then the ignore wins and the function is left unwrapped.

### Untraced blocks: `evalkit.untraced`

```python
@evalkit.untraced
def warm_cache():
    ...

@evalkit.untraced
async def poll_queue():
    ...

with evalkit.untraced():
    run_migrations()

async with evalkit.untraced():
    await refresh_embeddings()
```

Nothing inside records a span: model calls, HTTP calls and their `traceparent`, database queries, function spans, log spans and other OpenTelemetry instrumentations' spans are all left out. The decorator works on sync and async functions and on generators, whose steps run untraced while the code consuming them is traced. The scope belongs to the thread or asyncio task that entered it, so a request served at the same time is traced as usual; a task or thread started inside the block stays untraced. Function tracing never wraps a function marked `@evalkit.untraced`. `untraced` works before `init()` and never raises.

### Health probes

Health and readiness probes are left out by default, both incoming (see [Web frameworks](#web-frameworks)) and outgoing. `trace_health_checks=True` traces them like any other request.

### From the environment

`EVALKIT_IGNORE_ROUTES`, `EVALKIT_IGNORE_URLS` and `EVALKIT_IGNORE_FUNCTIONS` take comma-separated patterns, which are added to the ones passed to `init()`:

```bash
EVALKIT_IGNORE_ROUTES="/metrics,GET /internal/*"
EVALKIT_IGNORE_URLS="metadata.google.internal,*.internal.example.com"
EVALKIT_IGNORE_FUNCTIONS="myapp.cache.*"
```

A pattern that cannot be read, such as a route without a leading `/`, a port that is not a number, or a value that is not a string, a compiled regex or a callable, is skipped with one warning that names it. `init()` never fails over one. The patterns are compiled once, when `init()` runs, and each request, call or function is checked against the list once.

## Errors

A span that failed with an exception records it by OpenTelemetry's exception conventions, the same way from the Python and the TypeScript SDK:

- Status `ERROR`, described as `"<type>: <message>"`, for example `openai.RateLimitError: Rate limit reached`. `error.type` holds the fully qualified class name: the module path without its private parts (`openai._exceptions` reads `openai`) and the class name; a builtin exception by its name alone (`ValueError`).
- One span event named `exception`, with `exception.type`, `exception.message` (at most 2 KiB), `exception.stacktrace` (at most 16 KiB, its start and its end kept, causes included) and `exception.escaped` (`true` when the exception propagated out of the span).
- `evalkit.exception.frames`: a JSON list of at most 64 frames, innermost first, each `{"file", "line", "col", "function", "module", "in_app"}` (`col` from Python 3.11, counted from 1).
- `evalkit.exception.source`: `"file:line"` of the innermost frame of your own code.
- `evalkit.exception.causes`: a JSON list of up to 5 `{"type", "message", "frames"}`, from what the exception was raised from (`__cause__`) or was raised while handling (`__context__`).
- `evalkit.exception.fingerprint`, only when you choose one.

The span also keeps `exception.type`, `exception.message`, `exception.stacktrace` and `error.source` as earlier releases wrote them. Nothing of a frame's local variables or of a call's arguments is read, and the exception's text goes through the same secret masking as the rest of the span, which also masks credential parameters (`?api_key=...`) of any URL in an exception or log message.

A frame is your own code (`in_app`) unless it is in the standard library, in `site-packages` or another install directory, frozen, or in EvalKit. Name the modules that are, or are not, yours whatever their path says:

```python
evalkit.init(..., in_app_include=["mycompany"], in_app_exclude=["mycompany.vendored"])
```

Errors are grouped by the receiver. To group them yourself, set a fingerprint for the code that runs from here on (scoped like `set_user`, per thread and per asyncio task), or on one function:

```python
token = evalkit.set_error_fingerprint("checkout-timeout")   # a string, or a list joined with "|"
...
evalkit.clear_error_fingerprint(token)

@evalkit.trace_function(error_fingerprint="payments-declined")
def charge(card): ...
```

A call to the SyntropyLabs API that the server refuses (`generate_scenarios`, `feedback`, `prompts.get`, `Eval`, `evaluate_simulation`) raises `evalkit.ApiError`; the simulated user's `SimulatedUserError` carries the same status and reason. Its message names the call, the status and the server's own reason, such as `POST /scenarios/generate: HTTP 400: No model to generate scenarios with. ...`; `status` (also `code`), `server_message`, `response_text` and `retry_after` (the seconds a 429 or 503 asked to wait, or None) carry the parts. It is an `urllib.error.HTTPError`, so code that catches that keeps working. Neither your subscription key nor a provider key the call carried appears in it.

Every call the SDK and the `evalkit` CLI make with your key (span export, these API calls, the voice test API, the coding-agent hooks) follows a redirect only within the same origin, or from http to https on the same host. A redirect anywhere else is refused and raises (or, for the exporter, reports) its own 30x status with the message `refused a redirect to <origin>: ...`, so the key never reaches a server a redirect names. A signed storage URL, which carries no key of yours, follows its redirects as before.

Model calls record the exception the provider raised, including one that ends a stream part way. To also record exceptions nothing in your app caught, pass `capture_unhandled=True` to `init()`. EvalKit then records each uncaught exception of the main thread (`sys.excepthook`), of another thread (`threading.excepthook`) and of an asyncio task or callback (the event loop's exception handler) as an error span, and hands it on to the hook that was installed before, so your own handler, or Python's default output, runs as it did.

## Identity

Every span can carry three ids. They group spans into sessions and users.

| Field | What it is | Where it shows up |
|---|---|---|
| `session_id` | One conversation or visit | The Sessions view, with the turns in order and the cost and latency of each session |
| `user_id` | The end user your app authenticated | The Users view, with volume, cost and failure rate per user. Per-user rate limits count by it too. |
| `device_id` | The installation or browser | Grouping before sign-in, when there is no user yet |

Set them for one trace:

```python
trace_id, end, ctx = evalkit.start_trace(
    "chat-turn", user_id="u_8123", session_id="conv_55", device_id="ios-9f2",
)
```

Or set them once for everything that follows, such as a request, a worker task or a whole script:

```python
evalkit.set_user(user_id="u_8123", session_id="conv_55")
...
evalkit.set_user()          # clears all three
```

`set_user()` stores the ids in a `contextvars.ContextVar`. A value set inside a request or an `asyncio` task stays in it and never leaks into another one. `evalkit.current_user()` returns the ids in effect.

Fields merge. `set_user(session_id=...)` followed by `set_user(user_id=...)` leaves both set, and a call with no arguments clears all three. `set_user()` returns a token, and `evalkit.clear_user(token)` restores the previous values.

Each field is resolved in this order, and the first value found wins:

1. An argument to `start_trace(...)`.
2. An id in the span's own attributes.
3. The parent span.
4. `set_user()` or `evalkit.session(...)`.
5. For `device_id` only, the `device_id` given to `evalkit.init()`.

Child spans inherit the ids of their trace, so the LLM calls, tool calls, database queries and HTTP calls in a trace all get the same three ids. Spans from other OpenTelemetry libraries keep the ids in effect where the span started, even though a background thread exports them.

Ids can also come from attributes on `start_trace`, `start_span` or a third-party OpenTelemetry span, under any of these names. When a span has more than one, the first name in the list that has a value wins.

| Field | Accepted attribute names |
|---|---|
| session | `evalkit.session_id`, `session.id`, `conversation.id`, `gen_ai.conversation.id`, `session_id` |
| user | `evalkit.user_id`, `user.id`, `enduser.id`, `user_id` |
| agent | `evalkit.agent_name`, `gen_ai.agent.name`, `agent.name` |

The device id is read only from `evalkit.device_id`.

The Django middleware fills `user_id` from `request.user`, and the FastAPI and Starlette middleware fill it from `scope["user"]`. They do this only for an authenticated user, and they use the first of `pk`, `id`, `identity`, `username` and `email` that has a value. A user id you set yourself wins.

Without these ids a trace is still recorded. It just cannot be grouped into a session or attributed to a user.

### Sessions

Wrap one conversation in `evalkit.session()`. Every span opened inside it joins that session:

```python
with evalkit.session("conv_55", user_id="u_8123"):
    answer = agent.run(message)

@evalkit.session("conv_55")        # also a decorator, sync or async
async def handle_turn(message): ...
```

On exit, the ids that were in force before the block come back. Concurrent requests or tasks never see each other's session. `user_id` is optional, and without it the current user is kept. A span that names its own session keeps it.

### Agents

Name the agent in code to group traces, sessions and scores by it:

```python
evalkit.set_agent("support-bot")                       # everything that follows
trace_id, end, ctx = evalkit.start_trace("turn", agent="planner")   # one trace
end_step, _ = evalkit.start_span("research", {"gen_ai.agent.name": "researcher"})  # a sub-agent
```

`set_agent` is scoped like `set_user`. It returns a token for `evalkit.clear_agent(token)`, and `evalkit.current_agent()` reads the current name. Spans carry the name in the attributes `evalkit.agent_name` and `gen_ai.agent.name`, and in the envelope field `agentName`.

Agent versions are detected automatically and listed under the agent's name. A version is defined by the system prompt, the tools, the model and the sampling parameters (temperature and top_p).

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

## Scenario simulation

Simulation tests your agent against simulated users in three steps. You generate scenarios from your agent's prompt and tools, play each one against your real agent in your own process, and grade the run with LLM-as-judge evaluators. The server routes need a plan with simulations.

> The live simulated user (`user_model`, `live_user`, the `transcript`, `ended_by` and `simulated_user_usage` results) and the scenario briefs that `generate_scenarios()` writes by default are in the next release after 0.3.3 (see `CHANGELOG.md`, Unreleased). With 0.3.3, `simulate_user()` replays scripted turns only and `generate_scenarios()` writes every turn out.

### Generate scenarios

`generate_scenarios()` has the server write test scenarios. Pass `provider`, `api_key` and `model` to generate with your own provider key, used for that request only and never stored (`provider="gemini"` and `"google"` are the same). `provider` and `model` without a key use your organization's connection for that provider; with none of them, your organization's text model under Models in the console is used. With none of those the API answers 400 naming both ways to fix it (add a model in the console, or pass a key), raised as `evalkit.ApiError` with that message:

```python
scenarios = evalkit.generate_scenarios(
    agent_instructions=SYSTEM_PROMPT,
    tools=["search_kb", "lookup_order", "create_ticket"],
    count=5,
    provider="anthropic",                 # or "openai" / "google"
    api_key="sk-ant-...",
    model="claude-haiku-4-5-20251001",
)
```

It returns a list of scenario dicts, and `count` defaults to 5. Nothing is saved on the server and no set id comes back: keep the list, or pass it on. To voice-test generated scenarios, write their turns out and play them inline: `evalkit.voicetest.run(url, format="pcm16", scenarios=evalkit.generate_scenarios(..., scripted_turns=True))` (see [Testing your voice bot](#testing-your-voice-bot)). It also accepts `function_schemas`, `context`, `rag`, `categories`, `temperature`, `reasoning_effort`, `max_completion_tokens`, `max_tokens`, `api_url` and `scripted_turns`.

By default each scenario is a brief for the live simulated user: its `persona`, `user_goal` (what the user wants and what would satisfy them), `hidden_info` (facts the user knows but shares only once the agent asks about them, as `{"key": {"value", "reveal_trigger"}}`), `success_criteria` (what a correct agent does) and its opening message in `starting_prompt`, with no later turns. `scripted_turns=True` writes every user turn out in `turns` instead, for replaying a conversation verbatim. Either way a scenario also carries `expected_tools`, `constraints`, `target_keywords` and `tool_fixtures`.

### Play them against your agent

`simulate_user()` plays each scenario against an entrypoint that runs one turn of your agent:

```python
def entrypoint(ctx: evalkit.SimContext) -> evalkit.AgentTurnResult:
    # ctx.message:    the simulated user's message for this turn
    # ctx.session_id: stable per scenario; use it to keep multi-turn context
    reply, calls = run_my_agent(ctx.session_id, ctx.message)
    # calls: [{"name": "lookup_order", "arguments": {...}, "result": {...}}], "error" for a failed call
    return evalkit.AgentTurnResult(text=reply, tool_calls=calls)

report = evalkit.simulate_user(
    entrypoint,
    scenarios,
    agent="support-bot",        # the agent under test, named on every span of the run
    user_model="sim-user",      # a model configuration of your organization, by name or id
    max_turns=10,
    tags=["ci"],
)
for result in report["results"]:
    print(result["name"], result["status"], result.get("ended_by"), result.get("simulated_user_usage"))
```

The entrypoint receives a `SimContext` with `message`, `session_id`, `state` and `turn`. It returns a string or an `AgentTurnResult` with `text`, `tool_calls` and `retrieved_context`. It can also be a coroutine function.

Each user turn comes, in order, from the scenario's scripted turns (`turns`, else `messages`, else `starting_prompt`), then from a `turn_events` entry scheduled for that turn (`{"at_user_turn": n, "message": ...}`), then, for a live scenario, from the simulated user. A scenario plays at most `max_turns` user turns, 12 by default.

| Parameter | Default | Meaning |
|---|---|---|
| `max_turns` | `12` | The most user turns one scenario plays. The live user plays at most 50, whatever this says. |
| `user_model` | `model` | The model configuration the simulated user runs on, by its name or id in your organization. A live scenario without one fails with the platform's "No model is configured for the simulated user". |
| `live_user` | `None` | `None` plays the live user for a scenario that has a `user_goal` or `conversation_plan` and no `turns`, so a turns-only scenario replays as written. `True` plays it after the scripted turns of any scenario; `False` never. |
| `agent` | none | Names the agent under test on every span of the run, so the run's traces list under that agent. |
| `metrics` | all | Which deterministic metrics score each scenario locally. |
| `tags` | none | Labels for the run. |
| `safe_mode` | `True` | Copied into `ctx.state["__safe_mode__"]`, for your agent to guard side effects. |
| `api_url` | `EVALKIT_API_URL`, then the client's | Where the user-turn requests go. |

#### The live simulated user

Each live turn is one `POST /simulations/user-turn` with the scenario's brief (persona, `user_goal` or else `conversation_plan`, `hidden_info`, `tool_fixtures`, `min_user_turns`), the conversation so far and the turn number. The platform plays the user on your model configuration and answers with the next message, or that the user is done because its goal was met or it gave up. The values in the tool fixtures' inputs, such as an order id, are details the user can hand over when the agent asks. The tool calls an `AgentTurnResult` reports go with the agent's reply: each with `name`, `arguments` and `result` or `error`, each field cut to 2,000 characters. They let the user tell whether what the agent says actually happened, such as a refund its tool refused, without ever quoting them.

Each user turn is recorded as its own `simulated_user` span under the scenario's root, with `evalkit.simulation.role: user`, the turn number, whether the user was done, the tokens and the cost. It names no agent, and evaluations never read it as the agent's turn, tool call or output.

A live scenario's result carries three more keys:

- `transcript`: the conversation, as `{"role", "content"}` messages.
- `ended_by`: `user` (the user was done), `max_turns`, or `error`.
- `simulated_user_usage`: `calls`, `input_tokens`, `output_tokens` and `cost_usd`, which is `None` when the model has no price.

When the platform cannot play a turn (no model, a refused key, an answer it cannot read, a limit), the scenario ends with status `ERROR` and the platform's reason in `error`.

Limits: at most 50 user turns per scenario; 120 user-turn requests a minute per environment; 5,000 simulated user turns per organization per UTC day, after which the platform answers `429` until midnight UTC. The simulated user runs on your own model configuration, so its calls are billed to your provider account, and the platform records their tokens and cost per environment; the Cost page shows that spend as Simulated user.

#### Traces and scores

Each scenario gets its own root span, named `scenario:<name>`, and its own session, `<simulation_id>:<run_id>:<scenario_id>`. The whole run shares one trace. Each scenario is also scored locally with `evaluate()`, against its `expected_tools`, `constraints` and `target_keywords`. `simulate_user()` returns a dict with `simulation_id`, `run_id` and `results`, one per scenario with `scenario_id`, `name`, `status`, `turns`, `scores` and, on failure, `error`.

### Grade the run

`evaluate_simulation()` grades a run against an evaluator collection, with a judge model that you supply the key for. `provider`, `model` and `api_key` are required. Scores come back per scenario and per criterion, with reasons, and they also appear in the dashboard:

```python
result = evalkit.evaluate_simulation(
    report["simulation_id"],
    collection_id="665f0c...",            # Evaluators → Collections
    provider="openai",
    model="gpt-4o",
    api_key="sk-...",
    max_tokens=1024,                      # optional judge output cap
    # run_id="run_...",                   # optional; defaults to the latest run
)

print(result["aggregate"])                # {"averageScore": ..., "passRate": ...}
for scn in result["scenarios"]:
    print(scn["name"], scn["overallScore"], scn["passed"])
    for m in scn["metrics"]:
        print("  -", m["ruleName"], m["score"], m["reason"])
```

The request goes to `POST /simulations/evaluate` with a 300-second timeout. The SDK removes `apiKey` from the request body that it records on the span.

## Coding agents

The `evalkit` command that comes with the SDK also connects coding agents. `evalkit coding` points a coding agent's own telemetry at your EvalKit environment. Its sessions then appear as one trace per turn, with the main agent, every subagent and everything they did. It supports Claude Code, Codex, Gemini CLI, Cursor, Windsurf and OpenCode.

```bash
evalkit coding install --vendor claude-code --key tk_live_...
evalkit coding install --vendor codex --key tk_live_...
evalkit coding install --vendor gemini-cli --key tk_live_... --capture full
evalkit coding install --vendor cursor --key tk_live_... --scope project
evalkit coding install --vendor opencode --key tk_live_...
evalkit coding status
evalkit coding doctor
evalkit coding backfill --vendor codex --last 5
evalkit coding uninstall --vendor codex
```

### Install options

- `--key`: your subscription key. Without it, `install` uses `EVALKIT_API_KEY` or the stored key.
- `--endpoint`: the OTLP endpoint. It defaults to the stored endpoint, else `https://api.syntropylabs.ai/v1/otlp`.
- `--tenant`: the tenant id that `doctor` reads traces back with. It is optional. See [Check the setup](#check-the-setup).
- `--scope user|project`: `project` writes into the current directory. A file there that receives the key must be one git leaves out of commits: see [Where the key goes](#where-the-key-goes). Codex has no project install.
- `--capture minimal|full`: whether prompt, reply and tool text leave your machine. It defaults to the stored mode, else `minimal`.
- `--no-traces`: send log events only. Spans are on by default wherever the vendor has them.
- `--no-subagents`: for Claude Code, write no hooks at all.
- `--dry-run`: print what would be written, and write nothing.
- `--managed`: for Claude Code, print a managed-settings snippet and write nothing.

### Backfill Codex replies

`evalkit coding backfill --vendor codex` reads Codex's own rollout files (`~/.codex/sessions/**/rollout-*.jsonl`). It sends the assistant replies that Codex's telemetry never exports, as one `codex.assistant_message` log record per message. It adds `codex.assistant_reasoning` when the rollout has reasoning text. Each record carries the turn's own OpenTelemetry trace id when the rollout recorded one.

The options are `--session <thread id>`, `--last N`, `--since <ISO>`, `--all`, `--dry-run` and `--force`. The command prints one summary line per session. It keeps a byte offset per file in `~/.config/evalkit/codex-offsets.json`, so running it again never sends the same message twice. It sends no text unless the stored capture mode is `full`.

### Where the configuration is stored

The key and endpoint are stored once in `~/.config/evalkit/config.env`, with mode 0600. `~/.config/evalkit/state.json` records exactly what was written. `uninstall` removes only that and restores any value it replaced. The key is never printed.

#### Where the key goes

The hooks of Cursor, Windsurf and OpenCode read the key from `config.env`, so their files hold none. Claude Code, Codex and Gemini CLI read it from their own settings, so `install` also writes it into one file of theirs:

| Vendor | User scope | `--scope project` |
|---|---|---|
| `claude-code` | `~/.claude/settings.json` | `.claude/settings.local.json`, never the shared `.claude/settings.json` |
| `codex` | `~/.codex/config.toml` | refused: Codex ignores `[otel]` in a project's `.codex/config.toml` |
| `gemini-cli` | `~/.gemini/.env` | `.gemini/.env` |

Every file that holds the key ends up mode 0600, whatever its mode was before, and `install` prints one `key stored in <file> (mode 0600)` line per file, with `was 0644` when it tightened one. In a project inside a git repository, the file must be one git leaves out: `install` refuses a file git already tracks (untrack it, or install with `--scope user`), and adds one it does not ignore yet to the repository's own `.git/info/exclude`, which is never committed. A reinstall at project scope takes the key back out of a shared `.claude/settings.json` that an earlier version wrote, and says so: if that file was ever committed, rotate the key.

### What you get per vendor

| Vendor | Tree per turn | Tool calls | Tool output | Prompt and reply | Subagents | Tokens and cost |
|---|---|---|---|---|---|---|
| `claude-code` | Yes | Yes | With `--capture full` | With `--capture full` | Yes | Yes |
| `codex` | Yes | When Codex emits them | With `--capture full` | With `--capture full` | No | Yes |
| `gemini-cli` | Yes | Yes | No | With `--capture full` | As `agent_call` spans | Tokens, no cost |
| `cursor` | Yes | Yes | With `--capture full` | With `--capture full` | Yes | No |
| `windsurf` | Yes | Yes | With `--capture full` | With `--capture full` | No | No |
| `opencode` | Yes | Yes | With `--capture full` | With `--capture full` | Child sessions | When OpenCode reports them |

- Claude Code: the tree is the agent's own spans, and `--no-traces` falls back to flat log events. Subagents nest under the `Agent` tool call. Tokens are on the span, and the cost comes from the `api_request` event.
- Codex: the tree is the turn span, and the receiver drops Codex's ~150 internal plumbing spans. The prompt comes from Codex and the reply from the rollout file, through the `Stop` hook or `backfill`. Tokens come from `sse_event` and the cost from `turn_cost`.
- Gemini CLI: the tree is made of `agent_call`, `llm_call` and `tool_call` spans.
- Cursor: the hooks build the tree with deterministic span ids. Subagents come from `subagentStart` and `subagentStop`. Cursor's hooks carry neither tokens nor cost.
- Windsurf: the tree is built the same way. Cascade has no subagent events.
- OpenCode: the plugin builds the tree, and child sessions nest under their parent turn. Tokens and cost are recorded when OpenCode reports them on the assistant message.

### What `install` writes

#### Claude Code

`install` writes `env` keys into `~/.claude/settings.json`, or `.claude/settings.local.json` with `--scope project`. The same file drives the VS Code and JetBrains versions.

Claude Code 2.1.282 and later ignore the telemetry variables in a project's settings files, `settings.local.json` included, and read them only from user or managed settings, the shell or `--settings`. A project install then adds the agent hooks only, and `install` says so; use the user scope to trace Claude Code's own spans and events.

- Always: `CLAUDE_CODE_ENABLE_TELEMETRY`, `OTEL_*_EXPORTER=otlp`, `OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf`, the endpoint, an `Authorization=Bearer` header and the resource attribute `evalkit.vendor=claude-code`.
- For span mode, which is on by default: `CLAUDE_CODE_ENHANCED_TELEMETRY_BETA=1`, `OTEL_TRACES_EXPORTER=otlp` and `OTEL_TRACES_EXPORT_INTERVAL=1000`. `--no-traces` removes these three.
- With `--capture full`: `OTEL_LOG_USER_PROMPTS`, `OTEL_LOG_ASSISTANT_RESPONSES`, `OTEL_LOG_TOOL_DETAILS`, `OTEL_LOG_TOOL_CONTENT`, `OTEL_LOG_RAW_API_BODIES` and `CLAUDE_CODE_OTEL_CONTENT_MAX_LENGTH=524288`. Claude Code cuts each body at 60 KB by default, which is smaller than its own system prompt, so the cap is raised to 512 K characters.

In span mode, Claude Code opens one trace per turn. A `claude_code.interaction` root has `llm_request` and `tool` children, and a subagent's work nests under the `Agent` tool's execution span. Content and cost still arrive as log events: `api_request`, `api_request_body`, `api_response_body`, `assistant_response`, `user_prompt`, `tool_result` and `subagent_completed`. The receiver merges them onto the matching span by trace and span id.

Unless you pass `--no-subagents`, `install` also adds `PostToolUse` and `SubagentStop` hooks. They have a 5-second timeout and always exit 0. They post `claude_code.tool_output` and `claude_code.subagent_stop`, which add the output of tools other than Bash and the subagent's last message.

`uninstall` deletes those keys and restores the previous values, including a key you had already set to the value EvalKit writes. It removes only the hooks whose command contains `coding hook --vendor claude-code`. It also remembers files written under the other `--scope`.

#### Codex

`install` writes an `[otel]` table between `# evalkit-managed-begin/end` markers in `~/.codex/config.toml`. Codex reads `[otel]` only from there and ignores it in a project's `.codex/config.toml`, so `--scope project` is refused for Codex. The table points the log, trace and metrics exporters at `<endpoint>/v1/{logs,traces,metrics}`. `--no-traces` writes `trace_exporter = "none"`. `install` refuses to run if an `[otel]` table already exists outside the markers.

With `--capture full`, `install` also merges `Stop` and `SessionEnd` hook entries into `~/.codex/hooks.json` and leaves any other hook alone. `Stop` has a 5-second timeout. `SessionEnd` has 3 seconds, because Codex clamps that event to 3.

Codex exports the turn span natively, with `codex.api_request`, `sse_event` token counts, `turn_cost`, `tool_result` and `user_prompt`. The event name is in the `event.name` attribute.

Codex never exports the assistant's reply, so the hook reads it from the rollout file that the CLI writes anyway. The hook posts `codex.assistant_message` and `codex.assistant_reasoning` with `conversation.id`, `turn.id`, `item.id` and `completion`. It uses the trace id that Codex used for that turn (`event_msg/task_started.trace_id`). Sessions from before 2026-09 lack that id, and the receiver then joins the records by `turn.id`.

Codex marks a newly written hook as untrusted and asks you to review it before it runs. `backfill` covers whatever the hook missed.

`uninstall` removes the block and only the hook entries whose command contains `coding hook --vendor codex`.

#### Gemini CLI

`install` writes a `telemetry` block into `~/.gemini/settings.json`. It sets `otlpProtocol: http`, sets `traces: true` unless you pass `--no-traces`, and leaves `logPrompts` false unless you pass `--capture full`. It also writes the `OTEL_EXPORTER_OTLP_HEADERS` line between `# evalkit-begin/end` markers in `~/.gemini/.env`. With `--scope project`, both go into the project's `.gemini/`, and `.gemini/.env`, which holds the key, is kept out of git.

Gemini CLI sends its own spans, with `gen_ai.operation.name` set to `agent_call`, `llm_call` or `tool_call`. It also sends `gemini_cli.*` events, correlated by `prompt_id`.

`uninstall` restores the previous `telemetry` values and removes the marker block.

#### Cursor

`install` writes 12 hook entries into `~/.cursor/hooks.json`. Each one runs `evalkit coding hook --vendor cursor --event ...` with a 5-second timeout. Other hooks are left alone.

Cursor has no telemetry export, so the hook builds the trace itself, with deterministic ids:

- The trace id is `sha256(conversation_id + generation_id)[:32]`.
- The turn's root span id is `sha256(generation_id)[:16]`.
- A tool span id is `sha256(tool_use_id)[:16]`, and the span starts at the current time minus `duration`.
- A subagent span id is `sha256(subagent_id)[:16]`, and its parent is `sha256(tool_call_id)[:16]`.

`beforeSubmitPrompt` opens the turn. `afterAgentResponse` and `stop` complete it with an enrichment record, and `subagentStop` completes the subagent.

`uninstall` removes only the entries whose command contains `coding hook --vendor cursor`. A reinstall also drops entries for events that EvalKit no longer uses.

#### Windsurf

`install` writes 6 hook entries into `~/.codeium/windsurf/hooks.json`, or `.windsurf/hooks.json` with `--scope project`. The trace is built the same way as Cursor's, with `trajectory_id` as the session and `execution_id` as the turn.

`pre_user_prompt` opens the turn. `post_run_command`, `post_write_code`, `post_read_code` and `post_mcp_tool_use` become tool spans, and `post_cascade_response` completes the turn. `uninstall` removes only EvalKit's entries, as it does for Cursor.

#### OpenCode

`install` writes the plugin to `~/.config/opencode/plugins/evalkit.ts`, with no key inside, and adds a `"plugin"` entry to `~/.config/opencode/opencode.json`. With `--scope project`, it writes `.opencode/plugins/evalkit.ts` and `opencode.json` in the current directory.

The plugin turns `session.*`, `message.updated`, `message.part.updated` and `tool.execute.before|after` events into the same span shapes. It reads the key from `~/.config/evalkit/config.env` at run time and posts OTLP JSON.

`uninstall` deletes the plugin file and removes only EvalKit's entry from `"plugin"`.

### Check the setup

`evalkit coding status` prints the endpoint, the masked key, the capture level and the last `doctor` result. For each vendor, it prints the scope, the capture level, whether traces are on and which hooks are installed.

`evalkit coding doctor` posts one synthetic turn: an `agent` root with an `llm_call` child and a `tool_call` child, plus one enrichment record. It then reads `GET <api>/v1/traces/<tenant>/<traceId>` back with the same key, up to 4 times, 0.75 seconds apart. It checks that the merged tree came back with at least 3 spans and a prompt.

The read API scopes traces by tenant. Without a tenant, the tenant in the path is `me`, which a receiver from 2026-09-15 on resolves to the key's tenant. So a plain `evalkit coding doctor` works against a current receiver.

`doctor` takes the tenant from `--tenant`, then `EVALKIT_TENANT_ID`, then the tenant that `install --tenant` stored. Only `install` stores it. Pass a tenant only to a receiver older than 2026-09-15. Such a receiver answers the `me` read with 403, and doctor reports `read back forbidden at <url>: this receiver predates the 'me' alias; pass --tenant <your tenant id> or update the receiver`.

A tenant that the key does not belong to gets `read back forbidden at <url>: the key belongs to a different tenant than '<tenant>'`. Any other failed read ends with `at <url>`. The URL in the message is the one that was read. The `exporter <endpoint>` part at the end of the line is the ingest endpoint.

The `hook` subcommand always exits 0 and never writes to stdout. It gives up after 5 seconds, so it cannot block the editor.

## Content capture and masking

Two separate controls decide what leaves your process. `capture_content` is the coarse switch, and `mask` is the fine one.

```python
evalkit.init(
    subscription_key="tk_live_...",
    capture_content=False,
)
```

`capture_content=False` keeps every metric and drops every payload.

- You keep tokens, cost, latency, TTFT, model, provider, finish reason, status, errors, tool names and call IDs, the span hierarchy, and `db.system`, `db.operation` and row counts.
- You lose prompts, completions, thinking text, refusal text, request and response bodies and headers, tool arguments and results, traced-function arguments and return values, SQL text and bound parameters, retriever queries, log message bodies, and voice transcripts (`evalkit.voice.v1.transcript.*`).
- The same holds for content other OpenTelemetry instrumentation puts on its spans, whatever its own content switch says: the GenAI conventions' `gen_ai.input.messages`, `gen_ai.output.messages`, `gen_ai.system_instructions`, `gen_ai.prompt`, `gen_ai.completion` and `gen_ai.retrieval.*` text, flattened message fields such as `gen_ai.prompt.0.content` and `llm.input_messages.0.message.content` (their role, tool name and finish reason stay), `input.value` and `output.value`, keys ending in `.observation.input`, `.trace.output` and the like, LiveKit Agents' `lk.pii.*` attributes, and the `content` and `message` of `gen_ai.*.message` and `gen_ai.choice` events.

Stripped spans carry `evalkit.content_captured=false`, so the dashboard can tell "capture is off" apart from "the SDK failed to read the body".

You can also set it with an environment variable, which helps when the same image ships to several environments:

```bash
export EVALKIT_CAPTURE_CONTENT=false
# or the standard OpenTelemetry variable, which EvalKit also honours:
export OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=false
```

The setting is resolved in this order: the `capture_content=` argument, then `EVALKIT_CAPTURE_CONTENT`, then `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`. If none is set, capture is on.

EvalKit's switch is broader than the OpenTelemetry one on purpose. The standard variable covers GenAI message content only. When EvalKit reads it, turning it off also removes database statements and traced-function arguments.

For finer control, pass a `mask` callback. It runs on every envelope just before the envelope is queued for export, whichever instrumentation produced it. That includes spans that came through the OpenTelemetry bridge from third-party instrumentors.

```python
import re

CARD = re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}\b")

def mask(span):
    if span.prompt:
        span.prompt = CARD.sub("<card>", span.prompt)
    if span.span_type == "db_query":
        return None          # return None to drop the span entirely
    return span

evalkit.init(subscription_key="tk_live_...", mask=mask)
```

Change the envelope and return it, or return `None` to drop it. If the callback raises, or returns anything other than an envelope or `None`, the span is dropped and a warning is logged.

A mask exists to keep content inside the process, so it fails closed. It is the only place in the SDK that does. Everywhere else, instrumentation failures are caught, and tracing degrades while your app keeps running.

When both controls are set, `capture_content` applies first, so `mask` sees the stripped envelope. The secret scrubber described next runs between the two.

### Secrets are masked before export

Every envelope goes through a secret scrubber before your `mask` callback runs and before anything leaves the process. The scrubber runs whether or not content capture is on. Turning capture off only ever removes more.

#### By key

The scrubber replaces the value of any object key that matches one of these names with `"***"`:

`api_key`, `api-key`, `apikey`, `secret`, `token`, `password`, `passwd`, `authorization`, `credential`, `credentials`, `subscription_key`, `subscription-key`, `x-subscription-key`, `cookie`, `set-cookie`, `private_key`, `access_key`, `client_secret`

The match is case-insensitive, on the whole key or on a segment delimited by `.`, `_` or `-`. It works recursively through objects and arrays. It also covers attribute values that are JSON strings, which are parsed, scrubbed and serialized again. So `subscriptionKey`, `X-Subscription-Key`, `http.request.api_key` and `credentials.password` are all masked.

`token` matches only as the whole key or the final segment, because it is also a telemetry word. `prompt_token_count`, `gen_ai.server.time_to_first_token_ms`, `input_tokens` and `tokenizer` are metrics, not credentials, and per-token prices such as `input_cost_per_token`, `input_cost_per_audio_token` and `output_cost_per_reasoning_token` are prices. Masking them would blank a dashboard column and protect nothing. `access_token`, `refresh_token` and `id_token` are masked.

camelCase keys are split at their capitals and matched the same way, so `accessToken`, `authToken` and `secretKey` are masked while `maxTokens`, `inputCostPerAudioToken` and a flag such as `hasToken` are not.

Booleans and numbers under a matching key become `"***"` as well, so the shape of the value gives nothing away.

`http.request.headers` and `http.response.headers` also go through the sensitive-header list: `authorization`, `cookie`, `set-cookie`, `x-api-key`, `api-key`, `x-auth-token`, `proxy-authorization`, `x-secret`, `x-access-token`, `x-subscription-key`, `subscription-key`, `token` and `password`.

#### By pattern

Inside any string, the scrubber replaces these patterns with their prefix followed by `***`. That covers attributes, event attributes, the operation, the prompt, the completion and the status message.

| Pattern | Becomes |
| ---------------------------------- | ------------- |
| `tk_live_[0-9a-f]{8,}`             | `tk_live_***` |
| `tk_test_[0-9a-f]{8,}`             | `tk_test_***` |
| `sk-[A-Za-z0-9_-]{16,}`            | `sk-***`      |
| `Bearer\s+[A-Za-z0-9._~+/=-]{8,}`  | `Bearer ***`  |
| `AKIA[0-9A-Z]{16}`                 | `AKIA***`     |
| `ghp_[A-Za-z0-9]{20,}`             | `ghp_***`     |

A string with no secret in it is kept byte for byte, JSON strings included. Nothing is reformatted.

#### URLs

`http.url`, `url.full`, `http.target` and `server.address` are always read as URLs, and `url.query` is read as a bare query string. Any other attribute value that is a single `http://`, `https://`, `ws://` or `wss://` URL and nothing else is read as a URL too, including values nested inside JSON strings.

In a URL, the userinfo is masked: `https://user:pass@host/x` becomes `https://***@host/x`.

A query or fragment parameter has its value replaced by `***` when its key is on the by-key list or the sensitive-header list. The same applies when the key is `key`, `sig` or `signature`, as the whole key or its final segment. Keys are matched case-insensitively after URL-decoding.

Every other parameter keeps its value and position. `?api_key=AKIA…&page=2` becomes `?api_key=***&page=2`, and `?q=hello` is left as it is. A URL inside free text, such as a prompt, a completion, an operation name or a log line, goes only through the pattern list.

#### Identity is not masked

Identity is left unmasked on purpose. Email addresses, user IDs, session IDs and device IDs pass through unchanged, because the Users view, per-user cost and session replay are built on them.

To turn the scrubber off, for example to debug your own auth failure:

```python
evalkit.init(subscription_key="tk_live_...", capture_secrets=True)
# or
export EVALKIT_CAPTURE_SECRETS=1
```

`capture_sensitive_headers=` and `EVALKIT_CAPTURE_SENSITIVE_HEADERS` are aliases of the same switch. When both spellings are set, `capture_secrets` wins. Credential headers are masked unless you turn the switch on.

## Configuration

These are the main `init()` options:

```python
evalkit.init(
    subscription_key="tk_live_...",
    service_name="my-service",
    base_url="https://api.syntropylabs.ai",   # trace ingest (default)
    api_url="https://api.syntropylabs.ai",    # control plane (default)
    environment="production",                 # production | staging | development
    debug=False,                              # log exports to stdout
    function_tracing=True,                    # auto-trace your functions (default)
    trace_packages=None,                      # extra sibling packages to trace
    capture_content=None,                     # None = env var, else True/False
    capture_secrets=None,                     # None = env var, else True/False
    capture_sensitive_headers=None,           # alias of capture_secrets
    capture_stream_bodies=None,               # None = env var, else True/False
    mask=None,                                # callable(envelope) -> envelope | None
    export_gzip=None,                         # None = env var, else True/False
    sample_rate=None,                         # None = OTEL_TRACES_SAMPLER, else 0.0-1.0
    capture_unhandled=False,                  # record uncaught exceptions
    ignore_routes=None,                       # incoming requests left untraced
    ignore_urls=None,                         # outgoing calls left untraced
    ignore_functions=None,                    # functions function tracing leaves alone
    trace_health_checks=False,                # True traces health probes too
    server_error_status_codes=None,           # None = ["400-599"]: answers a request span is an error for
)
```

`init()` never raises and never stops your app. An invalid option (a `base_url` that is not an `http://` or `https://` URL, an empty key, a negative or non-numeric size) makes the SDK a no-op with one warning that names each problem, and never repeats the key. `EVALKIT_DISABLED=true`, or OpenTelemetry's `OTEL_SDK_DISABLED=true`, does the same without the warning. A no-op SDK records nothing, patches nothing and starts no thread; its decorators return your function unchanged. An integration that fails to install, whatever it raises, is skipped and the others still are. A second `init()` call returns the first client, and warns once when its options differ from the first call's.

`init()` also takes these options:

| Option | Default | Meaning |
| --- | --- | --- |
| `max_export_batch_size` | `512` | When this many spans are waiting, the queue is exported at once. No export request carries more spans than this. |
| `scheduled_delay_ms` | `5000` | How often, in milliseconds, the background thread exports |
| `max_queue_size` | `4096` | The most spans waiting for export. When the queue is full, the oldest span that is not a model call is dropped. |
| `max_queue_bytes` | 32 MiB | About how many bytes the spans waiting for export may hold. Over it, the oldest spans that are not model calls are dropped first. |
| `max_body_bytes` | 64 KiB | The largest HTTP body recorded per request or response |
| `max_value_bytes` | 16 MiB | The most one value (a prompt, a completion, an attribute) keeps, in UTF-8 bytes. A longer value keeps its start and its end around `…[cut N bytes]…`, and `evalkit.truncated.<field>` holds its full size. `OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT` or `OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT` lowers it. |
| `function_rate_limit` | `100` | Spans a second each traced function records; `0` records every call |
| `log_level` | `WARNING` | The lowest level a log record needs to become a `log` span (`EVALKIT_LOG_LEVEL`) |
| `log_rate_limit` | `50` | Log spans a second |
| `sample_rate` | `1.0` | The share of traces kept, decided from the trace id as OpenTelemetry's `TraceIdRatioBased` sampler does, so a trace is kept or left out whole. Model calls, tool calls and failed spans are always kept. Without it, `OTEL_TRACES_SAMPLER` and `OTEL_TRACES_SAMPLER_ARG` are read (`traceidratio`, `parentbased_traceidratio`, `always_on`, `always_off`). |
| `capture_unhandled` | `False` | Record uncaught exceptions. See [Errors](#errors). |
| `in_app_include`, `in_app_exclude` | `None` | Module prefixes that are, or are not, your own code in an exception's frames |
| `app_version` | `None` | Recorded on every span as `evalkit.app_version` |
| `device_id` | `None` | The device id for spans that have none of their own |
| `ignore_routes`, `ignore_urls`, `ignore_functions` | `None` | Requests, outgoing calls and functions kept out of traces. See [Keeping things out of traces](#keeping-things-out-of-traces). |
| `trace_health_checks` | `False` | Trace health and readiness probes like any request |
| `server_error_status_codes` | `["400-599"]` | The answers an incoming request's span is an error for: codes (`503`) and inclusive ranges (`"500-599"`). With `["500-599"]` a 4xx is the caller's mistake and stays `OK`. Outgoing calls are not affected. A value that is not such a list is skipped with one warning and the default stays. See [Web frameworks](#web-frameworks). |

`service_name` defaults to `unknown`. `environment` is recorded on every span as `evalkit.environment`, and every span also carries `evalkit.sdk_version`. With `debug=True`, the exporter logs each export, retry and auth failure at `DEBUG` level on the `evalkit` logger.

Spans are batched and exported in the background, and the queue is flushed at exit. To export the queue at any other point, call `flush()`:

```python
evalkit.flush()
```

It returns whether the receiver took everything that was queued, within `timeout` seconds (5 by default). Before `init()` it returns `False`; it never raises, whatever the receiver or the `base_url` does.

`evalkit.stats()` tells how recording and exporting are going, for a health check or a debug page:

```python
{"queued": 12, "dropped_queue_full": 0, "dropped_bytes_budget": 0, "dropped_export_failed": 0,
 "export_failures": 0, "last_error": None, "circuit_state": "closed", "queued_bytes": 48211,
 "dropped_circuit_open": 0, "dropped_rate_limited": 0, "dropped_sampled": 0, "exported": 5120,
 "enabled": True}
```

`circuit_state` is `closed`, `open`, `half_open` or `disabled`.

### How spans are exported

The SDK sends spans to `{base_url}/v1/ingest` with your key in the `X-Subscription-Key` header. Each request times out after 10 seconds.

- The queue goes out in requests of at most `max_export_batch_size` spans and 4 MiB of JSON, measured in UTF-8 bytes (text outside ASCII is sent as UTF-8, not escaped). A span larger than 4 MiB goes in a request of its own.
- Each request is gzip-compressed and sent with `Content-Encoding: gzip`. To send plain JSON, pass `export_gzip=False` or set `EVALKIT_EXPORT_GZIP=false`. A receiver without compressed ingest answers 415, or 400 because it reads the gzip bytes as JSON. The SDK then sends the same request uncompressed. Unless that is refused with 400 too, every later request goes uncompressed, and the SDK logs one warning.
- A 413 splits the request in half, and each half is sent again, down to a single span. A span that is still refused is dropped with a warning that names it and gives its size.
- A 5xx response or a network error is retried up to 3 times, after 0.2, 0.6 and 1.8 seconds. When the retries run out, the rest of the queue being exported is dropped rather than sent into the same failure.
- Any other 4xx response drops that request's spans.
- A 401 or 403 is not retried, and the rest of the queue being exported is dropped. The first refusal logs a warning that the receiver refused the subscription key. After 3 in a row, the SDK stops exporting for the rest of the process and logs a warning saying so. A successful export resets the count.
- Failed exports never log a line each. The first failure logs one warning; after it, at most one warning every 5 minutes says how many exports failed and how many spans were dropped since the last one. A response body in a warning is cut to 200 characters. `evalkit.stats()` has the counts and the last error.
- After 3 export cycles in a row that the receiver did not take (no answer, 5xx, 429 or a refused key), a circuit breaker opens: for 30 seconds the SDK drops spans as they are recorded, which only counts them, and sends nothing. Then one small batch of at most 16 spans probes the receiver. If it is taken, exporting resumes; if not, the circuit opens again for twice as long, up to 5 minutes.
- A span larger than 8 MiB keeps the start and the end of its longest values, each cut around a `…[cut N bytes]…` marker with its full size in `evalkit.truncated.<field>`, until it fits. As a last step, the attributes are replaced by a single `trace.truncated` marker, and the events, prompt and completion are removed. A span that still does not fit is dropped.

### Environment variables

| Variable | Effect |
| --- | --- |
| `EVALKIT_API_URL` | Sets the control-plane base for `Eval()`, feedback, prompts, `generate_scenarios()`, the live simulated user of `simulate_user()`, `evaluate_simulation()` and voice test runs. It does not change where traces go, except a voice test run's own `voice.call` traces. |
| `EVALKIT_CAPTURE_CONTENT` | `false` drops payloads. See [Content capture and masking](#content-capture-and-masking). |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT` | The same, read after `EVALKIT_CAPTURE_CONTENT` |
| `EVALKIT_CAPTURE_SECRETS` | `1` turns off secret masking. |
| `EVALKIT_CAPTURE_SENSITIVE_HEADERS` | An alias of `EVALKIT_CAPTURE_SECRETS`, read after it |
| `EVALKIT_CAPTURE_STREAM_BODIES` | `false` stops teeing streamed HTTP bodies. |
| `EVALKIT_EXPORT_GZIP` | `false` sends export requests uncompressed. See [How spans are exported](#how-spans-are-exported). |
| `EVALKIT_FUNCTION_TRACE` | Exactly `false` turns off function tracing. |
| `EVALKIT_COUNT_FOREIGN_LLM` | `1`, `true` or `yes` keeps the token counts of foreign LLM spans. |
| `EVALKIT_QUIET` | `1`, `true`, `yes` or `on` stops the evaluation-run link from printing. |
| `EVALKIT_DISABLED` | `1`, `true`, `yes` or `on` makes the SDK a no-op: nothing is recorded, patched or sent. |
| `OTEL_SDK_DISABLED` | The same, as OpenTelemetry defines it |
| `EVALKIT_LOG_LEVEL` | The lowest level a log record needs to become a `log` span, such as `INFO`. See [Logging](#logging). |
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | The share of traces kept when `sample_rate` is not passed. See [Configuration](#configuration). |
| `OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT`, `OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT` | The most one value keeps, in bytes, when lower than `max_value_bytes` |
| `EVALKIT_IGNORE_ROUTES`, `EVALKIT_IGNORE_URLS`, `EVALKIT_IGNORE_FUNCTIONS` | Comma-separated patterns added to `ignore_routes`, `ignore_urls` and `ignore_functions`. See [Keeping things out of traces](#keeping-things-out-of-traces). |
| `EVALKIT_VOICETEST_CACHE` | Where `evalkit voice-test` keeps downloaded caller audio. See [Testing your voice bot](#testing-your-voice-bot). |

An argument to `init()` or to the function wins over its environment variable, except for the `EVALKIT_IGNORE_*` lists, which are added to the options. The capture variables and `EVALKIT_EXPORT_GZIP` accept `1`, `true`, `yes` or `on`, and `0`, `false`, `no` or `off`. For any other value, EvalKit logs a warning and keeps the default.

The `evalkit` command also reads `EVALKIT_API_KEY`, `EVALKIT_SUBSCRIPTION_KEY`, `EVALKIT_OTLP_ENDPOINT`, `EVALKIT_CONTENT_CAPTURE` and `EVALKIT_TENANT_ID`. The last four override the values that `evalkit coding install` stored.

## Links

- Website: https://syntropylabs.ai
- Documentation: https://syntropylabs.ai/docs

## License

Apache License 2.0. See [LICENSE](LICENSE).
