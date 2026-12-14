# Coding agents: what `evalkit coding` writes and reads

The docs site covers setup and what each vendor exports, in [Trace a coding agent](https://syntropylabs.ai/docs/coding-agents) and [What each vendor exports](https://syntropylabs.ai/docs/coding-agents/vendors). This page keeps the install options and the files and events behind them.

## Install options

- `--key`: your subscription key. Without it, `install` uses `EVALKIT_API_KEY` or the stored key.
- `--endpoint`: the OTLP endpoint. It defaults to the stored endpoint, else `https://api.syntropylabs.ai/v1/otlp`.
- `--tenant`: the tenant id that `doctor` reads traces back with. It is optional. See [Check the setup](#check-the-setup).
- `--scope user|project`: `project` writes into the current directory. A file there that receives the key must be one git leaves out of commits: see [Where the key goes](#where-the-key-goes). Codex has no project install.
- `--capture minimal|full`: whether prompt, reply and tool text leave your machine. It defaults to the stored mode, else `minimal`.
- `--no-traces`: send log events only. Spans are on by default wherever the vendor has them.
- `--no-subagents`: for Claude Code, write no hooks at all.
- `--dry-run`: print what would be written, and write nothing.
- `--managed`: for Claude Code, print a managed-settings snippet and write nothing.

## Backfill Codex replies

`evalkit coding backfill --vendor codex` reads Codex's own rollout files (`~/.codex/sessions/**/rollout-*.jsonl`). It sends the assistant replies that Codex's telemetry never exports, as one `codex.assistant_message` log record per message. It adds `codex.assistant_reasoning` when the rollout has reasoning text. Each record carries the turn's own OpenTelemetry trace id when the rollout recorded one.

The options are `--session <thread id>`, `--last N`, `--since <ISO>`, `--all`, `--dry-run` and `--force`. The command prints one summary line per session. It keeps a byte offset per file in `~/.config/evalkit/codex-offsets.json`, so running it again never sends the same message twice. It sends no text unless the stored capture mode is `full`.

## Where the configuration is stored

The key and endpoint are stored once in `~/.config/evalkit/config.env`, with mode 0600. `~/.config/evalkit/state.json` records exactly what was written. `uninstall` removes only that and restores any value it replaced. The key is never printed.

### Where the key goes

The hooks of Cursor, Windsurf and OpenCode read the key from `config.env`, so their files hold none. Claude Code, Codex and Gemini CLI read it from their own settings, so `install` also writes it into one file of theirs:

| Vendor | User scope | `--scope project` |
|---|---|---|
| `claude-code` | `~/.claude/settings.json` | `.claude/settings.local.json`, never the shared `.claude/settings.json` |
| `codex` | `~/.codex/config.toml` | refused: Codex ignores `[otel]` in a project's `.codex/config.toml` |
| `gemini-cli` | `~/.gemini/.env` | `.gemini/.env` |

Every file that holds the key ends up mode 0600, whatever its mode was before, and `install` prints one `key stored in <file> (mode 0600)` line per file, with `was 0644` when it tightened one. In a project inside a git repository, the file must be one git leaves out: `install` refuses a file git already tracks (untrack it, or install with `--scope user`), and adds one it does not ignore yet to the repository's own `.git/info/exclude`, which is never committed. A reinstall at project scope takes the key back out of a shared `.claude/settings.json` that an earlier version wrote, and says so: if that file was ever committed, rotate the key.

## What `install` writes

### Claude Code

`install` writes `env` keys into `~/.claude/settings.json`, or `.claude/settings.local.json` with `--scope project`. The same file drives the VS Code and JetBrains versions.

Claude Code 2.1.282 and later ignore the telemetry variables in a project's settings files, `settings.local.json` included, and read them only from user or managed settings, the shell or `--settings`. A project install then adds the agent hooks only, and `install` says so; use the user scope to trace Claude Code's own spans and events.

- Always: `CLAUDE_CODE_ENABLE_TELEMETRY`, `OTEL_*_EXPORTER=otlp`, `OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf`, the endpoint, an `Authorization=Bearer` header and the resource attribute `evalkit.vendor=claude-code`.
- For span mode, which is on by default: `CLAUDE_CODE_ENHANCED_TELEMETRY_BETA=1`, `OTEL_TRACES_EXPORTER=otlp` and `OTEL_TRACES_EXPORT_INTERVAL=1000`. `--no-traces` removes these three.
- With `--capture full`: `OTEL_LOG_USER_PROMPTS`, `OTEL_LOG_ASSISTANT_RESPONSES`, `OTEL_LOG_TOOL_DETAILS`, `OTEL_LOG_TOOL_CONTENT`, `OTEL_LOG_RAW_API_BODIES` and `CLAUDE_CODE_OTEL_CONTENT_MAX_LENGTH=524288`. Claude Code cuts each body at 60 KB by default, which is smaller than its own system prompt, so the cap is raised to 512 K characters.

In span mode, Claude Code opens one trace per turn. A `claude_code.interaction` root has `llm_request` and `tool` children, and a subagent's work nests under the `Agent` tool's execution span. Content and cost still arrive as log events: `api_request`, `api_request_body`, `api_response_body`, `assistant_response`, `user_prompt`, `tool_result` and `subagent_completed`. The receiver merges them onto the matching span by trace and span id.

Unless you pass `--no-subagents`, `install` also adds `PostToolUse` and `SubagentStop` hooks. They have a 5-second timeout and always exit 0. They post `claude_code.tool_output` and `claude_code.subagent_stop`, which add the output of tools other than Bash and the subagent's last message.

`uninstall` deletes those keys and restores the previous values, including a key you had already set to the value EvalKit writes. It removes only the hooks whose command contains `coding hook --vendor claude-code`. It also remembers files written under the other `--scope`.

### Codex

`install` writes an `[otel]` table between `# evalkit-managed-begin/end` markers in `~/.codex/config.toml`. Codex reads `[otel]` only from there and ignores it in a project's `.codex/config.toml`, so `--scope project` is refused for Codex. The table points the log, trace and metrics exporters at `<endpoint>/v1/{logs,traces,metrics}`. `--no-traces` writes `trace_exporter = "none"`. `install` refuses to run if an `[otel]` table already exists outside the markers.

With `--capture full`, `install` also merges `Stop` and `SessionEnd` hook entries into `~/.codex/hooks.json` and leaves any other hook alone. `Stop` has a 5-second timeout. `SessionEnd` has 3 seconds, because Codex clamps that event to 3.

Codex exports the turn span natively, with `codex.api_request`, `sse_event` token counts, `turn_cost`, `tool_result` and `user_prompt`. The event name is in the `event.name` attribute.

Codex never exports the assistant's reply, so the hook reads it from the rollout file that the CLI writes anyway. The hook posts `codex.assistant_message` and `codex.assistant_reasoning` with `conversation.id`, `turn.id`, `item.id` and `completion`. It uses the trace id that Codex used for that turn (`event_msg/task_started.trace_id`). Sessions from before 2026-09 lack that id, and the receiver then joins the records by `turn.id`.

Codex marks a newly written hook as untrusted and asks you to review it before it runs. `backfill` covers whatever the hook missed.

`uninstall` removes the block and only the hook entries whose command contains `coding hook --vendor codex`.

### Gemini CLI

`install` writes a `telemetry` block into `~/.gemini/settings.json`. It sets `otlpProtocol: http`, sets `traces: true` unless you pass `--no-traces`, and leaves `logPrompts` false unless you pass `--capture full`. It also writes the `OTEL_EXPORTER_OTLP_HEADERS` line between `# evalkit-begin/end` markers in `~/.gemini/.env`. With `--scope project`, both go into the project's `.gemini/`, and `.gemini/.env`, which holds the key, is kept out of git.

Gemini CLI sends its own spans, with `gen_ai.operation.name` set to `agent_call`, `llm_call` or `tool_call`. It also sends `gemini_cli.*` events, correlated by `prompt_id`.

`uninstall` restores the previous `telemetry` values and removes the marker block.

### Cursor

`install` writes 12 hook entries into `~/.cursor/hooks.json`. Each one runs `evalkit coding hook --vendor cursor --event ...` with a 5-second timeout. Other hooks are left alone.

Cursor has no telemetry export, so the hook builds the trace itself, with deterministic ids:

- The trace id is `sha256(conversation_id + generation_id)[:32]`.
- The turn's root span id is `sha256(generation_id)[:16]`.
- A tool span id is `sha256(tool_use_id)[:16]`, and the span starts at the current time minus `duration`.
- A subagent span id is `sha256(subagent_id)[:16]`, and its parent is `sha256(tool_call_id)[:16]`.

`beforeSubmitPrompt` opens the turn. `afterAgentResponse` and `stop` complete it with an enrichment record, and `subagentStop` completes the subagent.

`uninstall` removes only the entries whose command contains `coding hook --vendor cursor`. A reinstall also drops entries for events that EvalKit no longer uses.

### Windsurf

`install` writes 6 hook entries into `~/.codeium/windsurf/hooks.json`, or `.windsurf/hooks.json` with `--scope project`. The trace is built the same way as Cursor's, with `trajectory_id` as the session and `execution_id` as the turn.

`pre_user_prompt` opens the turn. `post_run_command`, `post_write_code`, `post_read_code` and `post_mcp_tool_use` become tool spans, and `post_cascade_response` completes the turn. `uninstall` removes only EvalKit's entries, as it does for Cursor.

### OpenCode

`install` writes the plugin to `~/.config/opencode/plugins/evalkit.ts`, with no key inside, and adds a `"plugin"` entry to `~/.config/opencode/opencode.json`. With `--scope project`, it writes `.opencode/plugins/evalkit.ts` and `opencode.json` in the current directory.

The plugin turns `session.*`, `message.updated`, `message.part.updated` and `tool.execute.before|after` events into the same span shapes. It reads the key from `~/.config/evalkit/config.env` at run time and posts OTLP JSON.

`uninstall` deletes the plugin file and removes only EvalKit's entry from `"plugin"`.

## Check the setup

`evalkit coding status` prints the endpoint, the masked key, the capture level and the last `doctor` result. For each vendor, it prints the scope, the capture level, whether traces are on and which hooks are installed.

`evalkit coding doctor` posts one synthetic turn: an `agent` root with an `llm_call` child and a `tool_call` child, plus one enrichment record. It then reads `GET <api>/v1/traces/<tenant>/<traceId>` back with the same key, up to 4 times, 0.75 seconds apart. It checks that the merged tree came back with at least 3 spans and a prompt.

The read API scopes traces by tenant. Without a tenant, the tenant in the path is `me`, which a receiver from 2026-09-15 on resolves to the key's tenant. So a plain `evalkit coding doctor` works against a current receiver.

`doctor` takes the tenant from `--tenant`, then `EVALKIT_TENANT_ID`, then the tenant that `install --tenant` stored. Only `install` stores it. Pass a tenant only to a receiver older than 2026-09-15. Such a receiver answers the `me` read with 403, and doctor reports `read back forbidden at <url>: this receiver predates the 'me' alias; pass --tenant <your tenant id> or update the receiver`.

A tenant that the key does not belong to gets `read back forbidden at <url>: the key belongs to a different tenant than '<tenant>'`. Any other failed read ends with `at <url>`. The URL in the message is the one that was read. The `exporter <endpoint>` part at the end of the line is the ingest endpoint.

The `hook` subcommand always exits 0 and never writes to stdout. It gives up after 5 seconds, so it cannot block the editor.

## Environment variables

The `evalkit` command reads `EVALKIT_API_KEY`, `EVALKIT_SUBSCRIPTION_KEY`, `EVALKIT_OTLP_ENDPOINT`, `EVALKIT_CONTENT_CAPTURE` and `EVALKIT_TENANT_ID`. The last four override the values that `evalkit coding install` stored.
