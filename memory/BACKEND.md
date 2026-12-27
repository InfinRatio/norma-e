# Host-managed long-term memory (v0.10.1)

Use this integration when the application and agent must read and update the same records. The SDK supplies interfaces and a Markdown implementation. The host supplies its database adapter, schema, connection lifetime and access control.

## Configure a session

Import `github.com/InfinRatio/norma-e/agentcore` and `github.com/InfinRatio/norma-e/memory`. Pass an initialized backend scoped to the authenticated user and workspace before calling `NewSession`.

```go
func withMemory(opts agentcore.Options, backend memory.Backend) *agentcore.Session {
    opts.Memory = &agentcore.MemoryOptions{
        Backend:     backend,
        AutoInject:  true,
        MaxInject:   3,
        Deduplicate: true,
    }
    return agentcore.NewSession(opts)
}
```

For file storage, existing callers can keep `Store: memory.NewStore(dir)`. Use keyed option literals. The new field changes the layout of unkeyed literals. The session snapshots memory options at construction. Create a new session to change authority. With neither field set, no built-in memory tools are registered. Setting both makes prompts fail. To bind the two tools outside a session, call `memory.BackendTools(backend)`.

## Implement the adapter

- `Search(ctx context.Context, query string, limit int) ([]memory.Memory, error)` returns authorized matches in descending relevance order. Respect cancellation and concurrent recalls. Return an empty slice for no hits and an error for a failed lookup. Populate ModTime for age warnings. Path is optional. RecallMemory requests five matches. AutoInject requests MaxInject (default three) before applying MaxInjectBytes.
- `SaveMemory(ctx context.Context, m memory.Memory) error` receives Name, Description, Type and Content from RecordMemory. Validate these fields, enforce write permissions and upsert by name within the authorized scope. Report success only after commit. Keep user and workspace identifiers outside tool arguments.
- To enable `IncludeIndexInPrompt`, also implement `MemoryIndex(ctx context.Context) (string, error)` from `memory.IndexBackend`. Return an authorized index body without a heading. The SDK adds the heading once per prompt. Missing support with an active backend causes prompts to fail.

Tool failures produce error results. Custom backend error details are withheld from the model. Auto-injection and index lookup errors wrap the backend error for the host and stop the prompt before adding the user message or calling the model. No automatic file fallback occurs.

## PostgreSQL integration checks

Point UI edits and the adapter at the same authorized records. If Markdown projections are needed, rebuild them from committed rows in the host. The SDK does not synchronize projections. Check that a tool write appears in the UI, that a UI edit appears in a fresh recall and the next relevant prompt, and that another user cannot read or overwrite the record.

Saved transcripts can retain earlier injections and tool results after an edit or deletion. Deduplication preserves history. The host must scope transcript access and handle retention or invalidation separately.
