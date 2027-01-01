# Model usage and hard token budgets

This guide is for hosts using the Go SDK. Metering is opt-in. The SDK keeps the existing session usage, transcript, provider response and context sizing semantics. A meter spans every provider instance that shares it, including calls outside a session.

## Configure one accounting pool

1. Obtain the remaining allocation for each exact model ID from your own records or provider. Deduct other clients' allocations first. Use zero for an exhausted model. Never initialize a restarted job from the original grant.
2. Set each model's MaxInput to an enforced upper bound on the entire input, including cached input, tools, images, server-added context and any tokens added by the gateway. Set the request output cap to a positive bound that the provider enforces on all output including reasoning. When these bounds are unavailable, leave that model out of the allowlist. A local text estimate cannot provide the guarantee.
3. Create a persistent ledger once in a private directory on a local filesystem. On subsequent launches open the same path with the same limits. Always stop on construction or storage errors. Creating a replacement ledger would discard previous spending.

This example constructs a provider without sending a request. The host supplies the endpoint, model, credentials, verified limits and a stable ledger path. The caller must set a positive output cap on direct OpenAI requests.

```go
func providerForRun(cfg llm.Config, path string, limits map[string]llm.TokenLimit, firstRun bool) (llm.Provider, *llm.TokenMeter, error) {
    if limits == nil {
        return nil, nil, errors.New("hard budget requires a model allowlist")
    }
    open := llm.OpenTokenMeter
    if firstRun {
        open = llm.CreateTokenMeter
    }
    meter, err := open(path, limits)
    if err != nil {
        return nil, nil, err
    }
    cfg.Meter = meter
    provider, err := llm.NewProvider(cfg)
    return provider, meter, err
}
```

Import the standard errors package and github.com/InfinRatio/norma-e/llm. Each limits entry maps cfg.Model to llm.TokenLimit{Total: remaining, MaxInput: enforcedInputBound}. The original limits stay fixed when reopening. The ledger already accounts for consumption since creation.

Share the returned meter with all additional llm.Config instances in that pool, including separate worker providers. Built-in summaries and retries on a configured provider use the same meter. For DeepSeek searches, explicitly share that meter through agentcore.Options.DeepSeekMeter for automatic session registration or tool.WebSearchConfig.DeepSeekMeter for direct tool construction. A custom provider must call meter.Reserve(model, maxOutput) before each attempt and attempt.Confirm(usage) exactly once on reliable final normalized usage. Leave failed or uncertain attempts outstanding. Custom transports must not retry invisibly. External tools, separate ledgers and other accounts are outside this meter.

For process-local use, llm.NewTokenMeter(limits) starts empty and loses all counters on restart. A nil limits map selects statistics only. An empty non-nil map denies all models. A nil meter disables both features. Session.Reset and Session.Resume leave a shared meter unchanged.

## Read the numbers

Call meter.Snapshot() and check the returned error before using the per-model map. Attempts counts reservations made before dispatch, so cancellation after reservation can leave an attempt even if the server never received it. Confirmed counts attempts with usable final usage. Attempts minus Confirmed counts in-flight and unresolved attempts. CacheReadTokens and CacheWriteTokens are included in InputTokens.

- Confirmed consumption equals InputTokens plus OutputTokens.
- Under a limit, committed capacity equals confirmed consumption plus Reserved. Available capacity equals Total minus committed capacity unless Breached is set.
- Each new attempt must fit MaxInput plus its actual requested output cap. The SDK does not lower a cap to fit. Under the hard limit, automatic HTTP redirects are disabled. Rejected reservations never reach the transport. Check errors.Is(err, llm.ErrTokenBudget) or inspect the terminal event's CompletionError.
- When final usage is missing, malformed, or interrupted, the full reservation stays held. A rejected HTTP request may therefore consume local capacity without a provider charge. There is no automatic refund or expiry. Before starting a new accounting period, stop outstanding calls and reconcile with the provider. Keep the old ledger for audit.
- If the provider reports more than a configured bound, the meter records the actual counts, sets Breached and blocks further attempts for that model. It cannot undo that charge. The guarantee depends on correct bounds and trustworthy usage. The meter does not enforce currency amounts, server tool fees or promotional pricing.

Persistent ledgers contain limits, model IDs and counters only. A sidecar lock serializes updates. A busy ledger returns an error. A crash may leave a .lock file. Before removing a stale lock, the operator must confirm that no process is accessing the ledger. A missing, corrupted or mismatched ledger must be investigated before resuming. Never edit its counters or restore an older snapshot over a live ledger.

## Offline verification

The llm meter tests use in-memory transports and counters. TestMeterArchivedAttempts also reads the private December 16 sample set if present. It applies synthetic bounds for regression only. It cannot establish a current balance or provider billing.
