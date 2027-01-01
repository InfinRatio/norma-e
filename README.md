# norma-e

norma-e is a Go SDK for building tool-using agents. It provides a streaming execution loop, host-controlled tool permissions, and conversation state behind `agentcore.Session`. It supports the Anthropic Messages, OpenAI Chat Completions, OpenAI Responses, and Gemini GenerateContent APIs.

norma-e is a fork of [Norma](https://github.com/Autumn-27/Norma), originally created by [Autumn-27](https://github.com/Autumn-27). Original copyright © 2026 Autumn-27. See [LICENSE](LICENSE) for the Apache 2.0 license and copyright notice.

Build with Go 1.26.3 or later. Import SDK packages under `github.com/InfinRatio/norma-e`, for example `github.com/InfinRatio/norma-e/agentcore`.

Starting with v0.8.0, use this module path when upgrading from earlier releases. Update your Go imports and replace the old module requirement with `go get github.com/InfinRatio/norma-e@v0.8.0`, then run `go mod tidy`.

The examples below describe the current branch. For the new [token meter](#token-usage-and-hard-budgets) and [memory controls](#context-and-session-state), use a revision containing those changes. The v0.8.0 command above covers the module path migration only.

## Packages

| Package | Responsibility |
|---|---|
| `llm` | Vendor-neutral message model (`Message`/`ContentBlock`/`StreamEvent`) + `Provider` interface. `NewProvider(Config{Format})` selects Anthropic Messages, OpenAI Chat Completions, OpenAI Responses, or Gemini GenerateContent. Each adapter normalizes streaming and tool calls into the same event type. The message model includes images, documents, audio and video. See [Multimodal input](#multimodal-input). |
| `tool` | `CoreTool` contract, fail-closed `Build` factory, `Registry`, a lightweight JSON-Schema validator, and the core tools: **Read, Write, Edit, MultiEdit, LS, Glob, Grep, Bash** (default set) plus opt-in **WebFetch** / **WebSearch** (network, permission-gated), **TodoWrite** (stateful planning), **AskUserQuestion** (structured mid-task questions), background-task tools (**TaskOutput/TaskStop/TaskList/Monitor**), and **deferred tools** — schemas withheld from the model to save context, discovered on demand via `SearchExtraTools` and invoked through `ExecuteExtraTool`. Read handles non-text inputs by content: images (PNG/JPEG/GIF/WEBP ≤5MB) and PDFs return native image/document blocks; docx/xlsx/pptx return extracted text (stdlib-only); UTF-16 text is transcoded; other binaries are reported, not shown. |
| `permission` | Evaluates allow and deny rules, tool policy, permission mode, and host approval. Deny rules take priority, including for deferred targets and nested agent calls. |
| `harness` | The loop: `Query` streams `Event`s (`iter.Seq2`), schedules tools that declare concurrency safety in parallel and other tools exclusively, pairs every `tool_use` with a `tool_result` (synthetic on deny/abort), enforces termination reasons, and threads cancellation. `QueryDeps` injects side effects for testing. |
| `compaction` | Context-window management with MicroCompact, AutoCompact, a circuit breaker, reactive recovery from prompt-too-long, and non-destructive `compact_boundary` summaries. Invoked skills are re-injected verbatim after each boundary so their instructions survive summarization. |
| `noa` / `noaadapter` | Optional model-driven compression. The adapter supplies a projected request view, the Compress tool, and durable archives. |
| `hook` | Eight lifecycle hooks (PreToolUse, PostToolUse, Stop, …) as Go callbacks that can block, rewrite input, inject context, or gate the Stop transition. |
| `subagent` | An `Agent` tool that delegates to isolated child agents reusing the same loop, with a recursion-depth guard and the enclosing tool permission policy. |
| `mcp` | Model Context Protocol integration built on the official Go MCP SDK: stdio, host-configured transports (including Streamable HTTP), and in-process tools exposed as `mcp__<server>__<tool>`. |
| `plan` | Plan mode: read-only exploration → `ExitPlanMode` presents a plan for approval → the permission mode flips mid-loop so the agent can implement. |
| `memory` | Persistent long-term memory: markdown-with-frontmatter files + a `MEMORY.md` index, relevance selection, staleness warnings, and `RecallMemory`/`RecordMemory` tools. |
| `skill` | Named, reusable instruction packages loaded from `SKILL.md` files (YAML frontmatter — `name`/`description`/`license`/`compatibility`/`mcps` — plus a Markdown body). A `Skill` tool injects a chosen skill's procedure on demand as standing guidance that survives compaction, and can unlock a skill's declared MCP tools on invocation. |
| `coordinator` | Coordinator mode: a top-level agent that decomposes work and delegates to isolated `worker` subagents — LLM-driven (Agent tool + system segment) or programmatic (`RunParallel` or heterogeneous `RunParallelTasks` fan-out). |
| `agentcore` | The public entry point: a stateful `Session` whose `Prompt` streams the loop, plus a one-shot `Run`. Aggregates everything above, and optionally persists an append-only JSONL transcript so a session can be resumed (`Session.Resume`). |

## Quick start

```go
prov, err := llm.NewProvider(llm.Config{Format: llm.FormatAnthropic, Model: "your-model-name"})
if err != nil { return err }
// or:  llm.Config{Format: llm.FormatOpenAI, BaseURL: "https://api.deepseek.com/v1", Model: "deepseek-chat"}

sess := agentcore.NewSession(agentcore.Options{
    Provider:       prov,
    SystemPrompt:   []string{"You are a helpful coding agent."}, // the SDK injects NO preset prompt
    PermissionMode: permission.ModeDefault,
    CanUseTool:     myApprovalCallback, // gates mutating tools
})

defer sess.Close()

for ev, err := range sess.Prompt(ctx, "Add a /health endpoint and run the tests.") {
    if err != nil { return err }
    switch ev.Kind {
    case harness.KindText:
        fmt.Print(ev.Text)
    case harness.KindResult:
        return ev.Terminal.CompletionError()
    }
}
```

## Token usage and hard budgets

**The quick start and CLI have no hard token limit by default.** `agentcore.Options.TokenBudget` can encourage the model to continue working. To stop requests before a per-model allocation is exhausted, attach an `llm.TokenMeter` to the provider.

For a new accounting period, supply a private ledger path, the exact model ID in `cfg.Model`, and two verified `int64` values. Set `remaining` to the tokens still available to this workload and `maxInput` to a provider-enforced upper bound on the entire input, including tools, media and cached context. The provider must also enforce the requested output cap, including reasoning.

```go
limits := map[string]llm.TokenLimit{
    cfg.Model: {Total: remaining, MaxInput: maxInput},
}
meter, err := llm.CreateTokenMeter(path, limits) // first launch only
if err != nil { return err }
cfg.Meter = meter
prov, err := llm.NewProvider(cfg)
if err != nil { return err }
// Pass prov to agentcore.NewSession as in the quick start.
```

On restart, use `llm.OpenTokenMeter(path, limits)` with the original limits. Stop on errors. Recreating the ledger loses prior spending. Share the meter across all providers drawing on that allocation and set the same meter on `agentcore.Options.DeepSeekMeter` for session-managed DeepSeek searches or `tool.WebSearchConfig.DeepSeekMeter` when constructing the tool directly. Neither entry point infers the meter from the provider.

- Each attempt, including a retry or built-in summary, reserves `MaxInput` plus the requested output cap before sending. A model outside the allowlist or insufficient capacity produces `llm.ErrTokenBudget`. Missing or unreliable final usage leaves the reservation in place.
- Read `meter.Snapshot()` for per-model totals. Add `InputTokens` and `OutputTokens` once. Input already includes cache reads and writes. `Reserved` tracks outstanding capacity. For statistics alone, use `llm.NewTokenMeter(nil)`.
- The meter cannot read a provider balance or guarantee a currency limit. Accurate enforcement depends on verified bounds, reliable usage and accounting for every client. See the [meter guide](llm/TOKEN_METER.md) for recovery, custom providers and shared ledgers.

## CLI demo

```bash
go build -o norma-e ./cmd/agentcore

ANTHROPIC_API_KEY=... ./norma-e -provider anthropic -model your-model-name
OPENAI_API_KEY=...    ./norma-e -provider openai    -model gpt-4o
OPENAI_API_KEY=...    ./norma-e -provider openai-responses -model your-model-name
./norma-e -provider openai -model gpt-4o -yes -p "summarize the go files here"
```

Mutating tools (Write/Edit/Bash) prompt for approval unless `-yes` is set. Supply your own system prompt with `-system FILE`.

## Model API formats

| CLI `-provider` | SDK `llm.Config.Format` | Path appended to the base URL | Environment defaults |
|---|---|---|---|
| `anthropic` | `llm.FormatAnthropic` | `/v1/messages` | `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` (default `https://api.anthropic.com`) |
| `openai` | `llm.FormatOpenAI` | `/chat/completions` | `OPENAI_API_KEY`, `OPENAI_BASE_URL` (default `https://api.openai.com/v1`) |
| `openai-responses` | `llm.FormatOpenAIResponses` | `/responses` | `OPENAI_API_KEY`, `OPENAI_BASE_URL` (default `https://api.openai.com/v1`) |
| `gemini` | `llm.FormatGemini` | `/models/{model}:generateContent` or `/models/{model}:streamGenerateContent?alt=sse` | `GEMINI_API_KEY`, `GEMINI_BASE_URL` (default `https://generativelanguage.googleapis.com/v1beta`) |

Set `-base-url` in the CLI or `llm.Config.BaseURL` in the SDK for a compatible gateway. Include any API prefix the gateway requires, such as `/v1` for the default OpenAI base URL, and leave off the path in the table. Supply the model identifier accepted by that endpoint. All four SDK adapters support streaming and non-streaming requests. The CLI uses streaming. Implement `llm.Provider` to connect a different protocol.

### Per-request generation settings

These settings and the worker callbacks below require a revision newer than v0.10.1. Use keyed struct literals when upgrading. The new fields change positional literals.

- Set `llm.Config.TopP` or override it with `llm.CompletionRequest.TopP`. Both accept a float64 pointer so zero is distinct from omission. Gemini uses `generationConfig.topP`, other adapters use `top_p`.
- `CompletionRequest.Thinking` overrides `Config.ThinkingType`. A nil `CompletionRequest.ReasoningEffort` inherits the configured effort. A pointer to an empty string clears it. An effective mode of `"disabled"` suppresses effort and Anthropic thinking budgets, including during summarization. Chat omits reasoning history and Anthropic omits thinking blocks from the wire copy. Responses omits the effort without forcing the server to disable reasoning.
- For Chat gateways requiring a boolean switch, set `Config.ChatThinkingField` to `llm.ChatEnableThinking`. Explicit enabled and disabled modes send `enable_thinking` instead of `thinking.type`. With no mode the switch is omitted.
- Set `Config.ThinkingBudget` or `CompletionRequest.ThinkingBudget` to an int pointer to supply Anthropic `budget_tokens` in enabled mode. The value must be positive and below the output limit. The host must check model-specific minimums and supported combinations of effort, sampling and thinking controls.

### Gemini Developer API

Use `llm.Config{Format: llm.FormatGemini, Model: model, Meter: meter}` with the model identifier and ledger configured above. This adapter requires a revision newer than v0.9.0. It uses [GenerateContent](https://ai.google.dev/api/generate-content) with text output and function calls. Keep `FormatOpenAI` for Gemini gateways exposing Chat Completions. The native adapter sends the key in `x-goog-api-key` and refuses redirects.

The SDK assembles the conversation locally and sends the selected history on each request. It sends `store: false` to opt out of [Google request logging](https://ai.google.dev/gemini-api/docs/logs-datasets) and uses no Interactions session ID. This setting does not guarantee zero data retention. A custom gateway must support the field. The adapter does not retry without it.

The default direct output cap is 8192 tokens. Usage includes tool prompt tokens in input and thinking tokens in output. Cached input is counted once. Missing or inconsistent final totals leave the meter reservation in place. `ThinkingType: "enabled"` requests thought summaries. `"disabled"` suppresses summaries and sets a zero thinking budget for Gemini 2.5 Flash models. Other models may still consume thinking tokens. Set `ReasoningEffort` only for a model accepting the corresponding `thinkingLevel`.

## Multimodal input

Use `Session.PromptBlocks` to submit ordered text and attachments in one user turn. The host authorizes these inputs directly. No filesystem tool call is required. Handle errors from the iterator and from the terminal event as in the quick start.

```go
for ev, err := range sess.PromptBlocks(ctx,
    llm.TextBlock("Before"), llm.ImageBlock(llm.MediaTypePNG, beforeBase64),
    llm.TextBlock("After"), llm.ImageBlock(llm.MediaTypePNG, afterBase64),
    llm.TextBlock("What changed?"),
) {
    if err != nil { return err }
    if ev.Kind == harness.KindText { fmt.Print(ev.Text) }
    if ev.Kind == harness.KindResult { return ev.Terminal.CompletionError() }
}
```

The **Read** tool returns native image blocks for PNG, JPEG, GIF, and WebP and native document blocks for PDF, up to 5 MiB per file. It extracts paragraphs, cell values, and slide text from DOCX, XLSX, and PPTX on every provider. Office text extraction omits page layout, charts, and embedded images. Hosts can reuse the same parser without a filesystem tool through `tool.ExtractOfficeText(ctx, kind, bytes, tool.OfficeTextOptions{...})`; choose limits appropriate for untrusted uploads. Skill preview/import can use `skill.ParseMarkdown`, which parses metadata and instructions without activating the skill or granting any tools. The host still validates fields, authorizes access, and manages storage.

Hosts can also build media attachments in a user `llm.Message` and pass it through `llm.CompletionRequest.Messages` or `harness.QueryInput.Messages`. Use `llm.ImageBlock(mediaType, base64)` for inline images or `llm.DocumentBlock(mediaType, base64)` for inline documents. For a remote image or document, construct a media block with `Source: &llm.BlockSource{Type: "url", URL: url}`. To reference an existing file, use `Source: &llm.BlockSource{Type: "file", FileID: id}`. The URL must be accessible to the configured provider. File IDs must belong to that provider and be accessible to the credentials used for the request.

| Wire format | Image sources | PDF sources | Office originals passed by the host | Tool-result media |
|---|---|---|---|---|
| Anthropic Messages | Base64, URL, file ID | Base64, URL, file ID | Unsupported | Native blocks inside `tool_result` |
| OpenAI Chat Completions | Base64, URL | Base64, file ID | Unsupported | Media follows the tool replies in a user message |
| OpenAI Responses | Base64, URL, file ID | Base64, URL, file ID | DOCX, XLSX, PPTX via Base64, URL, or file ID | Native parts inside `function_call_output.output` |
| Gemini GenerateContent | Base64, URI with MIME type | Base64, URI with MIME type | Unsupported | Native `functionResponse.parts` on supporting models |

Use `llm.MediaTypeDOCX`, `llm.MediaTypeXLSX`, or `llm.MediaTypePPTX` with `DocumentBlock` for inline Office files. Set `Source.Filename` to preserve a filename on OpenAI requests. The SDK supplies a default filename for inline PDF and these Office formats. Set `Source.Detail` for OpenAI image inputs or Responses PDF inputs. The accepted detail levels depend on the API and model. For PDF URL or file ID references, set `Source.MediaType` to `llm.MediaTypePDF`. Gemini requires this field. The other adapters accept its omission. OpenAI-compatible gateways must support the listed wire shapes to accept these attachments.

`Session.Prompt`, the CLI, and subagent prompts accept text. Agents using those entry points can read local attachments through `Read`. PostToolUse hooks receive flattened text. MicroCompact clears stale media-bearing tool results, and the compaction summarizer sees media placeholders. MCP image results retain their image blocks. Other non-text MCP results become notices. For remote MCP endpoints, use `mcp.NewClientWithTransport` with an explicitly configured official SDK transport. Address restrictions, redirect policy, credentials, tenant isolation, and subprocess allowlists remain the host’s responsibility. `mcp.DiscoverTools` and `mcp.ConvertResult` can also adapt an existing official MCP client session without starting a second connection.

### Audio, video and request limits

Gemini accepts inline `llm.AudioBlock("audio/wav", data)` and `llm.VideoBlock("video/mp4", data)` with Base64 data, including with a nil media policy. The adapter uses `inlineData` for embedded media. For `fileData`, provide a full HTTPS or gs URI in a URL source or in a file source’s `FileID`, together with `MediaType`. The host supplies an accessible URI and selects a model that supports the MIME type and input location. The SDK does not upload files, generate media or start realtime sessions.

Set `cfg.Media` before calling `llm.NewProvider(cfg)` to apply limits. With nil policy, the Anthropic and OpenAI adapters retain their existing image and document handling and reject audio or video locally. A non-nil policy checks attachment support strictly, including media nested in tool results. The following example assumes a Chat Completions gateway that accepts both extensions. Enable only formats your deployment supports.

```go
cfg.Media = &llm.MediaPolicy{
    ChatInputAudio: true, ChatVideoURL: true,
    MaxImages: 4, MaxRequestBytes: 16 << 20,
}
```

- `llm.AudioBlock("audio/wav", data)` sends Base64 WAV as `input_audio`. MP3 uses `audio/mpeg` or `audio/mp3`. `llm.VideoBlock("video/mp4", data)` sends a data URI in `video_url`. A `BlockVideo` with a URL source uses that URL directly. These are input extensions for compatible Chat gateways. They do not enable realtime sessions or media generation.
- `Supports` can narrow the adapter's supported inputs. For unsupported inputs on any built-in adapter, including audio/video on Anthropic and Responses, optionally supply `Resolve` to produce text or supported attachments. The SDK labels converted content and validates it once without recursive conversion. Missing support produces `llm.ErrUnsupportedMedia`. Hosts supply codecs, transcription and frame selection. Callbacks can run again on later turns. Keep them local or account for external calls separately.
- Positive limits apply to the converted request. `MaxRequestBytes` bounds the complete serialized JSON body. `MaxImages` counts image blocks. For `MaxMediaTokens`, `MaxAudioSeconds` or `MaxVideoFrames`, provide conservative whole-unit bounds via `Measure` for each relevant outgoing attachment. Missing measurements or exceeded limits return `llm.ErrMediaBudget` before HTTP and token reservation. Zero disables each limit. These limits do not replace the per-model token meter. Custom providers implement their own wire conversion and enforcement.

### Optional session media storage

Set `opts.Media` before calling `agentcore.NewSession(opts)`. By default inline data remains in history. This example stores new inline user and tool attachments separately and replaces older or duplicate media with references, using a six-message window.

```go
opts.Media = &agentcore.MediaOptions{
    Store: agentcore.FileMediaStore(privateDir),
    KeepRecent: 6, Deduplicate: true,
    EnableRecall: true, MaxRecallBytes: 5 << 20,
}
```

Use a durable private directory inaccessible to agent tools and untrusted writers. The store keys raw bytes by SHA-256. URL and provider file references stay external. Keep the same store available across resume and retain objects as long as transcripts or archives need them. Old inline history is not migrated. Missing or corrupt objects fail on load. The host manages deletion and isolation.

After context projection, older or repeated attachments can become text references. `KeepRecent` counts messages including assistant and tool turns. Zero disables age-based replacement. The media filter preserves current prompt attachments and repetitions within the newest message. `Pin` exempts selected references from replacement. `Preview` can supply an existing description, thumbnail or key frames for older references. NOA archives use references for stored media. The original bytes live in the store.

`EnableRecall` registers the permission-gated `RecallMedia` tool. Its `id` must match a stored attachment registered in this session. `MaxRecallBytes` limits the returned raw payload per call (zero disables the limit). Supply `Clip` to support paired `start_seconds` and `end_seconds` for audio or video. The host receives the full attachment for clipping. Request limits still apply when sending the result.

## Tool permissions

`AllowedTools` and `DisallowedTools` accept exact tool names or `*`. Argument selectors such as `Bash(git:*)` are unsupported and deny calls to the named tool. For argument-specific approval, evaluate the arguments in the host's `CanUseTool` callback and leave the tool subject to approval. The permission policy gates tool calls. Process and filesystem isolation are the host's responsibility.

Deferred tools omit their schemas from the model's tool list. The model can request their schemas through `SearchExtraTools` and invoke unlocked targets through `ExecuteExtraTool`. Both the wrapper and the target are checked. Child agents inherit the enclosing query's allow and deny rules and default permission mode. An explicitly configured child mode can further restrict calls.

## Run completion and plan approval

`Session.Prompt` streams text and reasoning as they arrive. Tool calls start after the model response finishes successfully. The harness assembles argument fragments by tool call and uses the same scheduling rules for streaming and non-streaming responses.

Read `KindResult` to determine the outcome. `Terminal.CompletionError()` returns the provider error when present or a typed `*harness.IncompleteError` with the terminal reason when the run stops early. `agentcore.Run` and `subagent.Run` return this error with any available final text.

`MaxDuration` is checked between model requests, including output recovery and token-budget continuations. A running model stream can finish. Tools use a deadline during normal execution. An optional `Settlement` can run after timeout under its own turn budget. Cancel the parent context to interrupt a running request.

Supply `PlanOptions.Approver` to authorize a transition out of read-only plan mode. With no approver, the session stays in plan mode. Set `PlanEachPrompt` to require a new approval for each user prompt. Supply `CanUseTool` separately for commands that still require individual approval.

A subagent explicitly configured with `permission.ModePlan` can be delegated to from a read-only parent. Every child tool call still passes the enclosing permission policy. Set `coordinator.Config.ConcurrentDelegation` for the default worker or `Definition.Concurrent` for a named read-only role to opt into concurrent scheduling when the worker provider, tools, and hooks support concurrent use. The parent query's concurrency limit applies to model-driven delegation. `RunParallel` and `RunParallelTasks` use `coordinator.Config.MaxParallel`. By default workers inherit the configured directory in RunParallel or the caller’s directory in AgentTool.

For per-run delegation set `Runs` on `coordinator.Config` or `subagent.Config` to a `subagent.RunCallbacks` value. The original `subagent.Run` signature is unchanged. Use `RunDetailed` for a full result, with task index -1 outside a batch.

1. `OnStart` receives the generated RunID through RunInfo and a child-only cancel function. Use TaskIndex for RunParallel or ParentToolUseID for Agent calls. Nested agents also carry ParentRunID. Hooks expose these IDs and the current ToolUseID. Approval callbacks can call `subagent.RunFromContext(ctx)`.
2. `Resolve` selects a host-approved Provider and WorkingDir per child. Nil and empty values inherit. An optional `RunOptions.Worker` can set per-child prompt, tools, registry, permission mode, limits and non-streaming mode. Never derive paths, credentials or authorization from model-supplied IDs or prompts. WorkingDir sets the tool directory and provides no filesystem sandbox. Parent tool restrictions still apply.
3. `OnEvent` receives read-only nonterminal events including cumulative usage. `OnFinish` receives one result per started child after any returned Cleanup runs, including on setup error. Callback-enabled children wait for canceled tools to exit before cleanup. Tools must honor cancellation and callbacks must be safe across concurrent runs. Tasks canceled before dispatch have no run or callbacks.
4. `coordinator.Result.Run` contains the same final metadata. Check UsageKnown before interpreting Usage. Missing counts and interrupted streams can leave partial totals. With worker Transcript enabled, load `store.AgentPath(result.SessionID, result.RunID)` and check TranscriptErr. A usage-only record can preserve partial stream counts without adding a replay message. A sidechain does not provide automatic resumption.

### Mixed-role workers and native non-streaming

Define roles with `coordinator.Config.Workers` (the default `"worker"` remains
available) and dispatch different roles in one bounded batch:

```go
cfg := coordinator.Config{
    PermissionMode: permission.ModePlan,
    WorkerTools:    approvedRegistry,
    MaxParallel:    3,
    Workers: map[string]subagent.Definition{
        "researcher": {Prompt: []string{"Research evidence."}, Tools: []string{"Read"}, PermissionMode: permission.ModePlan, Concurrent: true},
        "reviewer":   {Prompt: []string{"Review the evidence."}, Tools: []string{"Read"}, PermissionMode: permission.ModePlan, Concurrent: true, NonStreaming: true},
    },
    Runs: subagent.RunCallbacks{
        Resolve: func(ctx context.Context, i subagent.RunInfo) (subagent.RunOptions, error) {
            // Resolve from host-owned configuration, never the model's prompt.
            return subagent.RunOptions{Provider: providers[i.AgentType]}, nil
        },
    },
}
results := cfg.RunParallelTasks(ctx, []coordinator.Task{
    {AgentType: "researcher", Prompt: "Inspect the first source", WorkingDir: sourceDir},
    {AgentType: "reviewer", Prompt: "Assess the second source", WorkingDir: reviewDir},
})
```

The same role definitions are exposed through `AgentTool()`. Each started child
has a distinct SDK-generated RunID; task indices or parent ToolUseIDs identify
its invocation even if the role and prompt are identical. Results retain task
order. `RunParallel(ctx, []string{...})` remains the uniform-role shortcut.

Return `RunOptions.Worker: &subagent.WorkerOptions{...}` from a resolver to
override a single invocation. Nil Prompt and Tools inherit the named definition;
non-nil empty Tools explicitly selects no capabilities. Registry may supply
isolated instances of already-authorized tools; the original schema, read-only,
concurrency and permission checks still constrain each replacement. A
resolver-selected permission mode cannot remove a role or enclosing permission
restriction, and positive limits can narrow existing role caps. The coordinator's
common permission mode is also a ceiling for every named role.

Set `Definition.NonStreaming: true` (or `Config.NonStreaming` for the default
worker) to call the provider's native `Complete` method. A
`WorkerOptions.NonStreaming` pointer selects a per-run override. Completed
messages, opaque reasoning signatures, parallel tool arguments, usage and
terminal reasons pass through the same harness; host events carry whole-response
text/reasoning instead of live token deltas. A failed Complete may still report
partial usage, which is not a settlement ledger.

## Context and session state

Use `agentcore.Options.Compaction` for the built-in automatic summarizer, or call `noaadapter.Enable` before creating the session to install model-driven compression. NOA requires a durable `ArchiveBaseDir`. Set `ModelContextLimit` to match the deployment. The adapter supplies its own request view and takes precedence over built-in compaction when both are configured.

- **Built-in summaries** leave the existing boundary in place when output is explicitly truncated, empty or contains only an analysis block. Plain-text digests from compatible endpoints can omit the stop reason. The summarizer respects the provider’s final HTTP retry decision and can still shorten the input after a context overflow.
- **NOA** measures the projected history including compression calls and results. After repeated attempts with insufficient savings, it temporarily hides `Compress`. New user input or other tool work resets that sequence. Original messages and archives remain available.
- **Long-term memory** uses `agentcore.MemoryOptions` with a store and `AutoInject: true`. Set `MaxInjectBytes` to a positive UTF-8 byte limit per prompt, including headings and separators. Oversized entries are skipped whole among the `MaxInject` candidates. `Deduplicate: true` keeps separate text blocks in history and sends one copy of repeated identical entries while the original is visible. A change in content or displayed age refreshes the entry. Both controls default to off. Existing single-block transcripts and explicit `RecallMemory` calls retain their behavior.

`Session.Usage()` accumulates token counts across completed prompts, including counts restored by `Session.Resume`. The usage reported in a prompt's events describes that prompt. When a transcript write fails, the session continues in memory and exposes the error through `Session.TranscriptError()` and the optional `OnWarn` callback. Resume reads complete JSONL records. On the first append after recovery from an incomplete last record, the store saves the original log as a sibling `.recovery-*` file before trimming that record. A malformed complete record causes resume to return an error.

## Examples

- `examples/custom-llm` — three provider configs + a custom non-coding prompt + a custom tool.
- `examples/coding-agent` — full coding agent with interactive permissions, a PreToolUse hook, and compaction.
- `examples/security-audit` — read-only auditor that delegates to a subagent.
- `examples/planner-memory` — per-prompt plan approval, separate tool approval, and persistent memory.
- `examples/coordinator` — parallel read-only workers with host-driven and model-driven delegation.

## Tests

```bash
go test ./...
```

The meter, summary and NOA archive replay tests read private local fixtures when available and skip those cases in a clean checkout. The repository includes synthetic tests for budget rejection, interrupted responses, memory injection and timeout recovery.

Tests cover provider adapters with local HTTP fixtures, tool execution and permission checks, transcript recovery, and simulated long sessions with NOA. The GitHub Actions workflow runs the suite on pushes and pull requests.
