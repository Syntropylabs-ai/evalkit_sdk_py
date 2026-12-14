# Voice bot tests and tracing: details

The docs site covers voice testing in [Test a voice bot](https://syntropylabs.ai/docs/voice), the scenarios file in [Voice test scenarios file](https://syntropylabs.ai/docs/voice/scenarios-file), scoring in [How a voice call is scored](https://syntropylabs.ai/docs/voice/scoring) and tracing a bot in [Trace a voice bot](https://syntropylabs.ai/docs/voice/tracing). This page keeps the details those pages leave out.

## Tracing a voice bot

### LiveKit Agents

The timings come from the messages the session adds to the conversation (`ChatMessage.metrics`, LiveKit Agents 1.4 and later). On earlier versions they come from `metrics_collected` and the user and agent state changes. On 1.4 and later EvalKit does not listen to `metrics_collected`, which is deprecated there and logs a warning for each listener.

### Why the frameworks' events, not their OpenTelemetry spans

Both frameworks have OpenTelemetry tracing, and EvalKit receives OpenTelemetry spans, but neither framework's spans give the turn the test caller measures:

- Pipecat's tracing is off unless the worker is built with `enable_tracing=True`. Its first `turn` span starts when the pipeline starts, a turn ends 2.5 seconds after the bot stops speaking unless the user speaks first, and the turn's transcripts and timings are on separate STT, LLM and TTS spans.
- LiveKit Agents splits a turn into a `user_turn` and an `agent_turn` span, and has renamed span attributes between minor versions. With LiveKit Cloud observability on, its spans reach EvalKit only if `evalkit.init()` ran before `livekit.agents` was imported; otherwise LiveKit gives them a tracer provider of its own.

The observer frames and session events the integrations use carry the times directly and have kept their names across versions.

## Running a test

A run downloads each line's audio once and checks it against the plan's sha256. Clips are cached by hash, in `~/.cache/evalkit/voicetest/audio` (`$XDG_CACHE_HOME/evalkit/voicetest/audio` when that is set, or `EVALKIT_VOICETEST_CACHE`, or `--cache-dir`), so a later run reuses them.

These `run` flags do more than the docs site says:

| Option | Meaning |
|---|---|
| `--scenario-set`, `--scenario` | A scenario set saved in the console, and optionally only some of its scenarios (repeatable). |
| `--max-turns N` | Caller lines after the opening of each caller with a goal that sets none, 1 to 20 (8 by default). With `--about` or `--scenarios`. |
| `--caller-provider`, `--caller-model`, `--caller-key-env` | The caller's model with your own key, read from the environment ([the caller's model](https://syntropylabs.ai/docs/voice#keys)). |
| `--repeats` | Calls per scenario (1 by default). |
| `--agent` | Score the run under a registered agent. |
| `--name` | The run's name. The default is `voice test <time>`. |

A `--tts-provider` other than `openai`, `google`, `elevenlabs` and `cartesia` reads its key from `<PROVIDER>_API_KEY`.

## The scenarios file

Persona names (`EXPERT`, `NOVICE`, `ADVERSARIAL`, `VAGUE`, `CONTEXT_SWITCHER`, `IMPATIENT`) are accepted in any case.

At most 50 scenarios a file, and 50 calls a run (scenarios times repeats). The same limits are checked before anything is sent, and a mistake names the file, the scenario and the field: `voice-tests.yaml: scenarios[0] ("Refund for a duplicate charge"): interrupt.turn must be a caller line from 1 to maxTurns (8), not 9`. Unknown fields are refused. snake_case spellings are accepted too (`success_criteria`, `max_turns`, `after_bot_ms`, `reveal_when`, `interrupt_after_bot_ms`, `silence_ms`, `max_ms`, `start_within_ms`, `mode` for `rule`), and the file may be a bare list of scenarios. In YAML, quote a line that is only `Yes` or `No` (YAML reads it as true or false) or that holds `: `.

## How a caller with a goal talks

- **A cut-in.** The request after a line that cut into the bot's answer sends the bot's audio from the end of the caller's line before the cut-in, with the point the cut-in began (`cutInAtMs`), so SyntropyLabs hears the answer that was cut as well as the reply to the cut-in, and keeps both in the conversation.
- **The conversation** is kept on the call: each turn's `heard` text and the caller's lines, in the scorecard's `call.transcript`. Voice Task Success judges it against the goal and the success criteria.
- **When a line cannot be had.** A rate limit or an overloaded model is asked again after its `Retry-After` while the call's time lasts. Any other refusal (a key the provider refused, for one) ends the call at once with the error `caller_turn_failed` in the provider's words, and the run exits with `2`: the testing side failed, which says nothing about your bot.

## What it prints

Each call's figures are printed as it ends. They are the response delay (p50, p95 and per turn), talk-over, planned interruptions and how fast the bot stopped, the longest silence, and the caller's own health. A caller with a goal also shows how many turns it took and the start and end of its conversation, and its health includes how long it took to decide its lines. A turn where the caller itself ran late is left out of the scores, and the summary says so. After the last call come the caller's model, the evaluators' results, Voice Task Success per call, the console link and the verdict:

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

A call that fails does not stop the run. If the bot refuses the connection, hangs up before the script ends, or the call runs past the plan's `maxCallMs`, the call is reported with an `error` and the run goes on to the next call. `--json` prints `runId`, `consoleUrl`, `passed`, `verdict`, `exitCode`, `interrupted`, `problems`, `caller`, `calls` (each with its `error`, `mode`, `figures`, `turnsTaken`, `transcript` and `recording`) and `run` (the API's own summary). Calls to the SyntropyLabs API that fail on the network or with a 5xx are retried with backoff. Creating the run carries the same `Idempotency-Key` on every attempt, so a create whose answer was lost is sent again without opening a second run.

## From Python

Exactly one of `about`, `scenarios` and `scenario_set` is required. `about` has SyntropyLabs write `callers` callers (1 to 20, 5 by default). `scenarios` takes the scenarios file's shape (callers with a `goal` or with `lines`), or the path of such a file (`evalkit.voicetest.load_scenarios(path)` reads one and raises `ScenarioError` naming the field at fault), or what `evalkit.generate_scenarios(...)` returns: scenarios written with `scripted_turns=True` play their `turns` as lines, and the others play as callers with a goal. `scenario_set="<scenarioSetId>"` plays a set saved in the console, and `scenario_ids=[...]` a subset of it (as does a list of ids in `scenarios` with `scenario_set`, as before). `max_turns` sets `maxTurns` where a caller with a goal sets none. `caller` takes `provider` (default `google`), `model` and `api_key`, all optional ([the caller's model](https://syntropylabs.ai/docs/voice#keys)). `voice` takes `provider` (`model` and `voice` are optional, as with `--tts-provider`), and `api_key` to synthesize with your own key ([the caller's voice](https://syntropylabs.ai/docs/voice#callers-voice)); without it your organization's stored key for the provider is used, and without `voice` your Text-to-Speech model. Each `CallOutcome` has `mode` (`scripted` or `dynamic`), `turns_taken` and `transcript`, and the `VoiceTestRun` has `caller`.

`run()` takes its subscription key from `subscription_key=`, else from the client `evalkit.init()` made, else from `EVALKIT_API_KEY` or `EVALKIT_SUBSCRIPTION_KEY`, and its API base from `api_url=`, `EVALKIT_API_URL`, then that client's `api_url`. The `voice.call` traces go through the `evalkit.init()` client when it sends under the run's key, and otherwise through a client of the run's own, which leaves your process's tracing as it was. It raises `VoiceTestSetupError` when the run cannot start. It returns a `VoiceTestRun` with `calls` (one `CallOutcome` each), `passed`, `verdict` and `exit_code`. `run_async()` is the same for code already inside an event loop. `evalkit.voicetest.check(url, format=...)` is the `check` command.

## Local tools

These need no backend:

- `evalkit voice-test init [PATH]` writes the starter scenarios file, `voice-tests.yaml` by default (JSON for a `.json` path), and refuses to overwrite one without `--force`.
- `evalkit voice-test check` makes one short call and says one recorded line, "Hello, can you hear me?". It reports whether the bot connected, whether it answered the line and how fast, the frames it sent that the format does not define, and hints such as "try `--format twilio`". `--first-speaker` sets the wait before the line, as for `run` (`auto` by default). It exits with `0` when the bot answered with no format errors, and `1` otherwise.
- `evalkit voice-test call --script script.json --out DIR` runs one scripted call (a caller with a goal needs the run's turn endpoint, so it runs only within `run`) and writes `recording.wav` (two channels at 16 kHz: the caller as sent, the bot as heard), `events.jsonl` and `call.json`. `--analyse` also writes `scorecard.json`. A line's audio is a WAV file, the deterministic synthetic speech signal, or a plan's `audio`.
- `evalkit voice-test refbot --format pcm16 --port 19500` runs the reference bot. Its delays, talk-over and interruptions are known, and it logs the ground truth, so you can try the caller with no bot of your own.

`python -m evalkit.voicetest` takes the same commands.
