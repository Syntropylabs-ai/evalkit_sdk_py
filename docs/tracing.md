# Tracing details

The docs site covers tracing in [What is traced automatically](https://syntropylabs.ai/docs/integrations/llm-providers), [Configuration and privacy](https://syntropylabs.ai/docs/sdk/configuration), [Errors and stack traces](https://syntropylabs.ai/docs/sdk/errors), [Sessions and users](https://syntropylabs.ai/docs/traces/sessions-and-users) and [OpenTelemetry and distributed tracing](https://syntropylabs.ai/docs/integrations/distributed-tracing). This page keeps the details those pages leave out.

## Initialization

Call `init()` once, as early as you can. Trace context, including the trace ID, then carries over to threads and async tasks without extra code.

Until `init()` has run, most SDK functions raise `RuntimeError("[evalkit] call evalkit.init() before using the SDK")`. The identity and agent helpers, `session()`, `current_trace_id()`, `with_trace()` and `evaluate()` work without it.

## What gets traced

- Databases: Redis, PyMongo (Motor included), asyncpg, psycopg 3, psycopg2 and PyMySQL, with query text and latency. psycopg2 also records each `connect()` as a `postgresql CONNECT` span, with `db.name`, `server.address` and `server.port`. A statement SQLAlchemy already records (through its OpenTelemetry instrumentation or `patch_sqlalchemy_engine`) is not recorded a second time by the driver underneath.

- SQLAlchemy is traced by its OpenTelemetry instrumentor when EvalKit creates the tracer provider. See [Spans from other OpenTelemetry instrumentors](#spans-from-other-opentelemetry-instrumentors). Otherwise, call `evalkit.patch_sqlalchemy_engine(engine)` or `evalkit.patch_async_sqlalchemy_engine(async_engine)`.

## Logging

Each record at `WARNING` or above that reaches the root logger becomes a `log` span, as if EvalKit had a handler there. It has none: `init()` changes no handler, formatter, filter or level, so your log output stays exactly as it was, `logging.basicConfig()` called after `init()` still configures the root logger, and an app with no handlers keeps Python's own output for warnings. A logger with `propagate=False` is not recorded unless you add an `EvalKitLoggingHandler` to it (`evalkit.install_logging_handler(client, logger_name)`, which adds only that handler).

Recording a log line never costs your app much:

- Only records at `log_level` and up are recorded, `WARNING` by default. Pass `log_level=logging.INFO` (or a name, `"INFO"`) to `init()`, or set `EVALKIT_LOG_LEVEL=INFO`, to record more.
- At most `log_rate_limit` records a second become spans, 50 by default, so a loop that logs on every pass records the first records of each second. The rest are counted in `evalkit.stats()["dropped_rate_limited"]`.
- A message longer than 8 KiB keeps its start and its end around a `…[cut N bytes]…` marker, and `evalkit.truncated.log.message` holds its full size in bytes.
- The SDK's own `evalkit` loggers are never recorded.

The span's operation is `log.<LEVEL>`, for example `log.ERROR`. Records at `ERROR` or above get status `ERROR`. The span has `log.level`, `log.message`, `log.logger`, `log.filename`, `log.lineno` and `log.funcname`. When the record has exception info, it carries the exception as described in [Errors and stack traces](https://syntropylabs.ai/docs/sdk/errors), with `exception.escaped` false, and also `error.message` and `error.stack`. A warning logged with an exception keeps status `OK`.

Every record also carries `trace_id` and `span_id`, so a format of your own can show them, for example `%(asctime)s %(levelname)s [%(trace_id)s] %(name)s: %(message)s`. A `trace_id` you pass in `extra=` is kept.

## Forked workers

A process forked after `init()` exports its own spans: gunicorn with `--preload`, `multiprocessing` with the `fork` start method, and Celery's prefork pool. The child starts its own export thread with new locks and an empty queue (what the parent had queued is the parent's to send), so its spans go out while it runs. A `multiprocessing` child, which ends without running `atexit`, also flushes as it ends. A Celery prefork child ends through billiard's own exit path, so send its last batch from a signal handler:

```python
from celery.signals import worker_process_shutdown

@worker_process_shutdown.connect
def flush_traces(**_):
    evalkit.flush()
```

Workers that import the app themselves (uvicorn `--workers`, the `spawn` and `forkserver` start methods) call `init()` on their own.

## Shutdown

What is queued when the process ends is sent by an `atexit` flush that takes at most 3 seconds, so a receiver that is down never holds up a deploy. uvicorn ends a worker (on `--workers`, `--reload` or a deploy) by re-raising the signal that stopped it, which runs no `atexit`, so the ASGI integrations flush on the lifespan shutdown, before the app reports it complete: `EvalKitMiddleware`, `create_litestar_middleware()` (Litestar answers the lifespan before any middleware, so the flush is made on the `Litestar` class) and `EvalKitDjangoMiddleware` under ASGI (Django's ASGI handler refuses the lifespan, so the SDK answers it for the handler). `init()` also chains SIGTERM and SIGINT: a handler your app installed is called as before, and where the default action would end the process without `atexit`, the queue goes out first and the signal then ends the process as it would have.

`evalkit.flush(timeout=5.0)` sends the queue now and waits at most `timeout` seconds; it returns whether the receiver took everything and never raises.

## Claude Agent SDK

The Claude Agent SDK runs the model in a subprocess, which the in-process patches cannot see. EvalKit wraps `claude_agent_sdk.query()` and `ClaudeSDKClient.receive_response()` and reads the tokens and cost from the final `ResultMessage`.

Each call becomes an `llm_call` span named `claude_agent_sdk.query`, with provider `anthropic`. Besides the tokens, it records the cost as `llm.cost_usd`, plus `gen_ai.finish_reason`, `llm.api_latency_ms` (the SDK's `duration_api_ms`) and `llm.num_turns`. `latency_ms` is the wall-clock time that EvalKit measures.

`init()` replaces `query` on the `claude_agent_sdk` module. A `from claude_agent_sdk import query` that runs before `init()` keeps the original function, so call `init()` first or call `claude_agent_sdk.query(...)`. `receive_response()` is patched on the class, so import order does not matter for it.

`init()` does this when `claude_agent_sdk` is installed. If you install it later, call `evalkit.patch_claude_agent_sdk()`.

## Spans from other OpenTelemetry instrumentors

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

The Django middleware leaves some headers out even with `capture_secrets=True`. It never records the request headers `Authorization`, `Cookie`, `X-Api-Key`, `X-Auth-Token`, `Proxy-Authorization`, `X-Secret`, `Token`, `Password` and `X-Subscription-Key`. It never records the response headers `Set-Cookie`, `Authorization`, `X-Api-Key` and `X-Subscription-Key`.

## Web frameworks

Each middleware records one `http_call` span per request, named after the method and the route template the request matched, such as `GET /orders/{order_id}` (`GET /orders/<int:order_id>` in Flask and Django), with the template in `http.route`. A request that matched no route keeps its path. It continues an incoming `traceparent` header, read by the W3C Trace Context rules: lowercase hex only, an all-zero id is ignored, and a later version with more fields after the flags is still joined. It also adds `X-Trace-Id` and `traceparent` headers to the response. The request's trace id stops being the ambient one when the request ends, so a span recorded later on the same worker thread, outside any request, starts a trace of its own.

The request and response bodies are kept up to `max_body_bytes` (64 KiB by default), and never by reading ahead of your app:

- The FastAPI, Starlette and Litestar middleware copy the request body from the messages your app receives, as it receives them, and the response body from the chunks it sends, as a list with a running length that stops at the limit. A body that was cut has `http.request.body.truncated` (or `http.response.body.truncated`) and `.bytes`, its full size.
- Flask and Django read the request body only when its `Content-Length` is under the limit. A streamed Flask response is never read to record it.
- The span of a streamed response ends after its last chunk is sent, so its latency covers the stream.
- Uploads (`multipart/*`, `application/octet-stream`, images, audio, video, archives and PDFs) are not kept, nor are `text/event-stream` responses and compressed responses.

When the app raises, the span records the exception (see [Errors and stack traces](https://syntropylabs.ai/docs/sdk/errors#where)): FastAPI and Starlette the one that propagated, Flask the exception its teardown is handed, Django the one its `process_exception` hook receives, Litestar the one its `after_exception` hooks are handed.

By default a request's span is an error for every 4xx and 5xx answer, with the exception the server answered with, also when a view raised what the framework answers with a status, such as `HTTPException(401)` or Django's `Http404` and `PermissionDenied`. A response that breaks off after it started is an error too. `server_error_status_codes` changes which answers count. `["500-599"]` follows OpenTelemetry's HTTP conventions, where a 4xx (a scanner probing `/.env`, an expired token, a body that fails validation) is the caller's mistake: the span keeps `http.status_code`, has status `OK` and records no exception, which suits a public API that bots probe; `[429, "500-599"]` also counts the 429s your app answers. Outgoing HTTP calls are not affected: a 4xx they get back is an error.

Health and readiness probes (`/health`, `/healthz`, `/health/live`, `/readyz`, `/livez`, matched by whole path segment, so `/healthcare` is recorded, and never under a record, so `/datasets/<id>/health` is the app's own route and is recorded) reach the app untraced through every middleware: no request span, no response headers, and nothing the handler records while it answers, such as a database ping, a traced function or a log line. Work the handler starts that runs on after the response, such as a background task or a thread, is traced as usual. `trace_health_checks=True` traces probes like any request, and `ignore_routes` leaves out more routes the same way. See [Keeping things out of traces](#keeping-things-out-of-traces).

- `EvalKitStarletteMiddleware` is the same class as `EvalKitMiddleware`, exported under a Starlette name.
- For Litestar, pass the middleware when you create the app: `Litestar(route_handlers=[...], middleware=[create_litestar_middleware()])`.
- `instrument_flask(app)` needs `init()` to have run first. It raises `RuntimeError` otherwise.
- Until `init()` runs, the FastAPI middleware passes requests through untraced. It traces HTTP requests only, so WebSocket and lifespan events pass through as well.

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

- `trace_function(name=None, attributes=None, capture_io=True, *, error_fingerprint=None)` and `trace_tool(...)` take the same arguments. `trace_tool` records a `tool_call` span, which counts toward the tool metrics. `error_fingerprint` groups this function's errors under a name of your own (see [Errors and stack traces](https://syntropylabs.ai/docs/sdk/errors#fingerprints)).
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

`start_span(name, attributes=None, parent_ctx=None)` opens a span under the current span, or under `parent_ctx` when you pass one. It returns an `end` function and the span's context. Call `end(status)` when the work is done. The status defaults to `"OK"`. `end("ERROR", exception=exc)` records the exception as described in [Errors and stack traces](https://syntropylabs.ai/docs/sdk/errors#where).

The status values the SDK defines are `"OK"`, `"ERROR"` and `"UNSET"`. `end()` sends the string exactly as you pass it.

A span from `start_span` does not become the current span. To make the spans opened inside a block its children, wrap the block in `with evalkit.with_trace(ctx):`.

`start_trace(name, attributes=None, session_id=None, device_id=None, user_id=None, agent=None)` opens a root span and makes it current until you call its `end`. It returns `(trace_id, end, ctx)`. Inside another span, it opens a child in that span's trace. Its `end` also takes the keyword arguments `status_message`, `prompt`, `completion`, `attributes` and `exception`, so the root span can show what was asked, what was answered and why it failed. The status message is cut to 2000 characters.

`start_http_trace(name, *, method, url, headers=None, request_body=None, attributes=None)` opens an `http_call` span in a new trace. Its `end(status, *, status_code=None, response_body=None, response_headers=None, exception=None, request_body=..., attributes=None)` records the response, and a request body read while the request ran.

`current_trace_id()` returns the id of the current trace. If no trace is active, it creates one.

## Keeping things out of traces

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

## Errors

A call to the SyntropyLabs API that the server refuses (`generate_scenarios`, `feedback`, `prompts.get`, `Eval`, `evaluate_simulation`) raises `evalkit.ApiError`; the simulated user's `SimulatedUserError` carries the same status and reason. Its message names the call, the status and the server's own reason, such as `POST /scenarios/generate: HTTP 400: No model to generate scenarios with. ...`; `status` (also `code`), `server_message`, `response_text` and `retry_after` (the seconds a 429 or 503 asked to wait, or None) carry the parts. It is an `urllib.error.HTTPError`, so code that catches that keeps working. Neither your subscription key nor a provider key the call carried appears in it.

Every call the SDK and the `evalkit` CLI make with your key (span export, these API calls, the voice test API, the coding-agent hooks) follows a redirect only within the same origin, or from http to https on the same host. A redirect anywhere else is refused and raises (or, for the exporter, reports) its own 30x status with the message `refused a redirect to <origin>: ...`, so the key never reaches a server a redirect names. A signed storage URL, which carries no key of yours, follows its redirects as before.

## Identity

How to set `session_id`, `user_id` and `device_id` is in [Sessions and users](https://syntropylabs.ai/docs/traces/sessions-and-users#set-the-ids-from-the-sdk). `user_id` is also what per-user rate limits count by.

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

### Sessions

When an `evalkit.session()` block exits, the ids that were in force before it come back. Concurrent requests or tasks never see each other's session. `user_id` is optional, and without it the current user is kept. A span that names its own session keeps it.

### Agents

`set_agent` is scoped like `set_user`. It returns a token for `evalkit.clear_agent(token)`, and `evalkit.current_agent()` reads the current name. Spans carry the name in the attributes `evalkit.agent_name` and `gen_ai.agent.name`, and in the envelope field `agentName`.

## Secret masking

The keys and headers whose values are masked are listed in [Secrets](https://syntropylabs.ai/docs/sdk/configuration#secrets).

### By key

Booleans and numbers under a matching key become `"***"` as well, so the shape of the value gives nothing away.

### By pattern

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

### URLs

A query or fragment parameter has its value replaced by `***` when its key is on the by-key list or the sensitive-header list. The same applies when the key is `key`, `sig` or `signature`, as the whole key or its final segment. Keys are matched case-insensitively after URL-decoding.

Every other parameter keeps its value and position. `?api_key=AKIA…&page=2` becomes `?api_key=***&page=2`, and `?q=hello` is left as it is. A URL inside free text, such as a prompt, a completion, an operation name or a log line, goes only through the pattern list.

### Turning masking off

`capture_sensitive_headers=` and `EVALKIT_CAPTURE_SENSITIVE_HEADERS` are aliases of `capture_secrets` and `EVALKIT_CAPTURE_SECRETS`. When both spellings are set, `capture_secrets` wins. Credential headers are masked unless you turn the switch on.

## Configuration

`init()` never raises and never stops your app. An invalid option (a `base_url` that is not an `http://` or `https://` URL, an empty key, a negative or non-numeric size) makes the SDK a no-op with one warning that names each problem, and never repeats the key. `EVALKIT_DISABLED=true`, or OpenTelemetry's `OTEL_SDK_DISABLED=true`, does the same without the warning. A no-op SDK records nothing, patches nothing and starts no thread; its decorators return your function unchanged. An integration that fails to install, whatever it raises, is skipped and the others still are. A second `init()` call returns the first client, and warns once when its options differ from the first call's.

A `server_error_status_codes` value that is not a list of codes and ranges is skipped with one warning, and the default stays.

`service_name` defaults to `unknown`. `environment` is recorded on every span as `evalkit.environment`, and every span also carries `evalkit.sdk_version`. With `debug=True`, the exporter logs each export, retry and auth failure at `DEBUG` level on the `evalkit` logger.

## How spans are exported

The SDK sends spans to `{base_url}/v1/ingest` with your key in the `X-Subscription-Key` header. Each request times out after 10 seconds.

- The queue goes out in requests of at most `max_export_batch_size` spans and 4 MiB of JSON, measured in UTF-8 bytes (text outside ASCII is sent as UTF-8, not escaped). A span larger than 4 MiB goes in a request of its own.
- Each request is gzip-compressed and sent with `Content-Encoding: gzip`. To send plain JSON, pass `export_gzip=False` or set `EVALKIT_EXPORT_GZIP=false`. A receiver without compressed ingest answers 415, or 400 because it reads the gzip bytes as JSON. The SDK then sends the same request uncompressed. Unless that is refused with 400 too, every later request goes uncompressed, and the SDK logs one warning.
- A 413 splits the request in half, and each half is sent again, down to a single span. A span that is still refused is dropped with a warning that names it and gives its size.
- No answer, a 429 or a 5xx response is retried up to 3 times, after about 0.2, 0.6 and 1.8 seconds, each wait spread between half and one and a half times that value. A `Retry-After` on a 429 or 503 sets the wait instead, up to 10 seconds, and one export spends at most 20 seconds waiting. When the retries run out, the rest of the queue being exported is dropped rather than sent into the same failure.
- Any other 4xx response drops that request's spans.
- A 401 or 403 is not retried, and the rest of the queue being exported is dropped. The first refusal logs a warning that the receiver refused the subscription key. After 3 in a row, the SDK stops exporting for the rest of the process and logs a warning saying so. A successful export resets the count.
- Failed exports never log a line each. The first failure logs one warning; after it, at most one warning every 5 minutes says how many exports failed and how many spans were dropped since the last one. A response body in a warning is cut to 200 characters. `evalkit.stats()` has the counts and the last error.
- After 3 export cycles in a row that the receiver did not take (no answer, 5xx, 429 or a refused key), a circuit breaker opens: for 30 seconds the SDK drops spans as they are recorded, which only counts them, and sends nothing. Then one small batch of at most 16 spans probes the receiver. If it is taken, exporting resumes; if not, the circuit opens again for twice as long, up to 5 minutes.
- A span larger than 8 MiB keeps the start and the end of its longest values, each cut around a `…[cut N bytes]…` marker with its full size in `evalkit.truncated.<field>`, until it fits. As a last step, the attributes are replaced by a single `trace.truncated` marker, and the events, prompt and completion are removed. A span that still does not fit is dropped.

## Environment variables

`EVALKIT_API_URL` does not change where traces go, except a voice test run's own `voice.call` traces. `EVALKIT_COUNT_FOREIGN_LLM` takes `1`, `true` or `yes`.
