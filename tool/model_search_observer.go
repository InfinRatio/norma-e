package tool

import (
	"context"
	"time"

	"github.com/InfinRatio/norma-e/internal/runmeta"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/transcript"
)

// ModelSearchAttempt describes one separate model-backed search invocation,
// not the parent agent's model call. ID is SDK-generated and unique per
// attempted call. The other IDs are correlation metadata; they may be empty
// when invoked without an agent/session. A caller may additionally bind its
// own authorized accounting identity in the callback context.
type ModelSearchAttempt struct {
	ID                                                                   string
	Backend, Model                                                       string
	SessionID, RunID, ParentRunID, ParentToolUseID, ToolUseID, AgentType string
	TaskIndex                                                            int
	MaxOutputTokens                                                      int
	StartedAt                                                            time.Time
}

// ModelSearchOutcome describes the search attempt, independently of whether
// the provider supplied trustworthy token usage.
type ModelSearchOutcome string

const (
	ModelSearchCompleted     ModelSearchOutcome = "completed"
	ModelSearchFailed        ModelSearchOutcome = "failed"
	ModelSearchUnknown       ModelSearchOutcome = "unknown"
	ModelSearchBudgetDenied  ModelSearchOutcome = "budget_denied"
	ModelSearchNotDispatched ModelSearchOutcome = "not_dispatched"
)

// ModelSearchResult is the terminal observation for an attempt. Dispatched
// means the SDK handed a request to the HTTP client, not that billing or
// network delivery was proven. UsageKnown is false for missing, incomplete or
// unreliable final usage; any Usage in that case is an observed partial count
// and is not a zero-charge assertion. ReservationCreated and MeterError
// describe the existing optional shared TokenMeter; observers must never
// reserve or confirm that same SDK attempt again.
type ModelSearchResult struct {
	ModelSearchAttempt
	Outcome            ModelSearchOutcome
	Dispatched         bool
	Usage              llm.Usage
	UsageKnown         bool
	ReservationCreated bool
	MeterError         bool
	FinishedAt         time.Time
}

// ModelSearchObserver optionally records model-backed search attempts outside
// the harness's normal provider accounting. OnStart may veto before metering
// or network access (e.g. failure to persist intent). OnFinish follows every
// OnStart/attempt, including a veto or budget denial, after any meter
// settlement. A returned callback error is propagated as a tool/search error.
// Callbacks are synchronous per attempt but may be concurrent across searches.
// OnFinish receives context without cancellation so it can record unknown
// outcomes; hosts should impose their own bounded persistence timeout.
// Neither callback receives queries, endpoints or credentials.
type ModelSearchObserver struct {
	OnStart  func(context.Context, ModelSearchAttempt) error
	OnFinish func(context.Context, ModelSearchResult) error
}

// modelSearchObserverError keeps a host callback's underlying error available
// to trusted callers without exposing potentially sensitive storage details
// through the model-visible web_search tool result.
type modelSearchObserverError struct {
	phase string
	cause error
}

func (e modelSearchObserverError) Error() string {
	return "model search observation failed (" + e.phase + ")"
}
func (e modelSearchObserverError) Unwrap() error { return e.cause }

func (o *ModelSearchObserver) enabled() bool {
	return o != nil && (o.OnStart != nil || o.OnFinish != nil)
}

func newModelSearchAttempt(ctx context.Context, backend, model string, maxOutput int) ModelSearchAttempt {
	attempt := ModelSearchAttempt{
		ID: transcript.NewAgentID(), Backend: backend, Model: model,
		SessionID: transcript.SessionIDFrom(ctx), ToolUseID: runmeta.Tool(ctx),
		TaskIndex: -1, MaxOutputTokens: maxOutput, StartedAt: time.Now().UTC(),
	}
	if meta, ok := runmeta.From(ctx); ok {
		attempt.RunID, attempt.ParentRunID, attempt.ParentToolUseID = meta.RunID, meta.ParentRunID, meta.ParentToolUseID
		if meta.SessionID != "" {
			attempt.SessionID = meta.SessionID
		}
		attempt.AgentType, attempt.TaskIndex = meta.AgentType, meta.TaskIndex
	}
	return attempt
}
