# Observing model-backed web searches

DeepSeek's server-side web search uses a separate Messages model invocation.
It does not flow through the host's normal agent provider, and its tokens are
not added to the enclosing harness turn's usage (which would incorrectly
attribute them to the parent model). Use the same optional `llm.TokenMeter`
for both providers to enforce a shared token budget. Custom hosts needing an
attempt record in their own accounting or trace store can also configure
`tool.ModelSearchObserver`:

```go
observer := &tool.ModelSearchObserver{
    OnStart: func(ctx context.Context, attempt tool.ModelSearchAttempt) error {
        // Persist attempt.ID and correlation fields in the host's store.
        // Return an error if it is not safe to proceed.
        return nil
    },
    OnFinish: func(ctx context.Context, result tool.ModelSearchResult) error {
        // Persist terminal outcome and usage against the same ID.
        // Never confirm the SDK TokenMeter a second time.
        return nil
    },
}
opts.DeepSeekMeter = sharedMeter
opts.DeepSeekObserver = observer
session := agentcore.NewSession(opts)
```

For direct `tool.NewWebSearch` or `tool.WebSearchProbe`, assign the corresponding
`WebSearchConfig.DeepSeekMeter` and `DeepSeekObserver` fields. The observer only
applies to the model-backed DeepSeek backend.

Each observation includes an SDK-generated attempt ID, backend/model, output
cap, start/finish times, and the current session/run/parent/tool IDs when
available. Programmatic probes without an agent may not have those
correlation fields. No API credentials, endpoint, or search query is included.
The observer also receives the calling context, allowing hosts to propagate
their own authorized accounting identity. Root harness runs get a unique
execution ID; child runs retain their existing managed execution ID.

* The start callback runs before reservation and HTTP dispatch. A returned
  error vetoes the request, and the finish event still reports a
  `not_dispatched` outcome. SDK callback errors are wrapped with a safe public
  error message, while `errors.Is` and `errors.As` can inspect the cause.
* `budget_denied` means the meter declined before sending HTTP.
  `Dispatched` means the request was handed to the HTTP client, not that
  delivery, provider charging or completion was proven.
* `completed` means a terminal frame arrived and the search did not fail.
  It does **not** imply that usage was reported. Explicit HTTP failures or a
  terminal search error have outcome `failed`. Lost/truncated streams have
  outcome `unknown`, even when enough hits were received to return results.
* `UsageKnown` requires a terminal frame, explicit final output count (zero
  may be valid) and consistent normalized usage. Otherwise the usage fields
  are partial observations, not the actual charge or proof of zero cost.
  Cached tokens are already part of total input.
* `ReservationCreated` reports whether the optional SDK meter accepted a
  reservation before dispatch. `MeterError` on a terminal result indicates a
  settlement error, including a provider-bound breach which may already
  have been durably recorded. A missing/uncertain final count leaves the
  reservation outstanding. Do not separately reserve or settle that same
  SDK attempt from the callbacks; use them to update the host's distinct
  audit or billing records.
* Callback execution is synchronous for each attempt, and may be concurrent
  across different searches. The finish callback receives a context that
  retains identity values without cancellation so interrupted attempts can
  be recorded; hosts are responsible for bounded persistence. An error
  returned by the finish callback surfaces as a tool/search error, without
  replaying the model request or its meter settlement.
* For observed calls, automatic HTTP redirects are disabled to preserve one
  attempt per observation. Any custom transport must likewise avoid hidden
  retries. Neither token accounting nor the observer guarantees a currency
  budget.

An SDK process crash after the start callback but before a finish callback
can still leave an unresolved attempt; maintain durable records and reconcile
them on the host. See [the token-meter guide](../llm/TOKEN_METER.md).
