package subagent

import (
	"context"
	"time"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/internal/runmeta"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/tool"
	"github.com/InfinRatio/norma-e/transcript"
)

// RunInfo is shared by the resolver, hooks, approval context and final result.
type RunInfo = runmeta.Info

// RunFromContext identifies the current child, including in approval handlers.
func RunFromContext(ctx context.Context) (RunInfo, bool) { return runmeta.From(ctx) }

// RunOptions is supplied by the host, never decoded from tool arguments.
// Nil Provider and empty WorkingDir inherit. Cleanup runs even on setup failure.
type RunOptions struct {
	Provider   llm.Provider
	WorkingDir string
	Cleanup    func()
	// Worker optionally resolves the configuration for this child only.
	// Nil retains the named Definition and all existing behavior.
	Worker *WorkerOptions
}

// WorkerOptions are host-only overrides. A nil Prompt or Tools inherits the
// definition; a non-nil empty slice deliberately clears it. Registry may
// supply isolated instances of the parent definition's tools, but cannot add
// a capability or relax its original checks. PermissionMode adds another
// restriction; it never replaces the named definition or enclosing policy.
// Positive limits can lower an existing bound; zero inherits it.
type WorkerOptions struct {
	Prompt         []string
	Tools          []string
	Registry       *tool.Registry
	PermissionMode permission.Mode
	MaxTurns       int
	MaxTokens      int
	MaxDuration    time.Duration
	MaxConcurrency int
	Temperature    *float64
	// NonStreaming selects ingress via Provider.Complete; nil inherits Definition.
	NonStreaming *bool
}

// RunCallbacks execute synchronously per child and concurrently across children.
// Tools must honor cancellation. OnFinish runs once after cleanup for each
// started run, including failed setup. It can receive a canceled context.
type RunCallbacks struct {
	OnStart func(context.Context, RunInfo, context.CancelFunc)
	Resolve func(context.Context, RunInfo) (RunOptions, error)
	// OnEvent receives non-terminal harness events. Treat payloads as
	// read-only. Usage events are cumulative within this run.
	OnEvent  func(context.Context, RunInfo, harness.Event)
	OnFinish func(context.Context, RunResult)
}

func (c RunCallbacks) active() bool {
	return c.OnStart != nil || c.Resolve != nil || c.OnEvent != nil || c.OnFinish != nil
}

const ReasonSetupFailed harness.TerminalReason = "setup_failed"

// RunResult reports child usage only. UsageKnown requires nonzero input and
// output for every completed call and no unaccounted streaming failure.
// Usage may still contain partial counts when false. It is not a billing ledger.
type RunResult struct {
	RunInfo
	Output             string
	Reason             harness.TerminalReason
	Err, TranscriptErr error
	Turns              int
	Usage              llm.Usage
	UsageKnown         bool
}

func newRunInfo(ctx context.Context, role, toolID string, index int, persist bool) RunInfo {
	parent, _ := RunFromContext(ctx)
	sid := transcript.SessionIDFrom(ctx)
	if persist && sid == "" {
		sid = transcript.NewSessionID()
	}
	return RunInfo{RunID: transcript.NewAgentID(), ParentRunID: parent.RunID, ParentToolUseID: toolID, SessionID: sid, AgentType: role, TaskIndex: index}
}

func runContext(ctx context.Context, info RunInfo) context.Context {
	if info.SessionID != "" {
		ctx = transcript.WithSessionID(ctx, info.SessionID)
	}
	return runmeta.WithRun(context.WithValue(ctx, depthKey, depth(ctx)+1), info)
}

type runRecorder struct {
	writer   *transcript.Writer
	recorded llm.Usage
	missing  bool
}

func (r *runRecorder) RecordBoundary(b llm.BoundaryMeta) {
	if r.writer != nil {
		r.writer.RecordBoundary(b)
	}
}

func (r *runRecorder) RecordMessage(m llm.Message, u llm.Usage) {
	if m.Role == llm.RoleAssistant && (u.InputTokens <= 0 || u.OutputTokens <= 0) {
		r.missing = true
	}
	r.recorded.Add(u)
	if r.writer != nil {
		r.writer.RecordMessage(m, u)
	}
}

func (r *runRecorder) finalizeUsage(t *harness.Terminal) bool {
	if u := t.Usage; u != r.recorded {
		// A failed stream can report tokens without producing a replayable turn.
		if r.writer != nil {
			r.writer.RecordUsage(llm.Usage{
				InputTokens:      u.InputTokens - r.recorded.InputTokens,
				OutputTokens:     u.OutputTokens - r.recorded.OutputTokens,
				CacheReadTokens:  u.CacheReadTokens - r.recorded.CacheReadTokens,
				CacheWriteTokens: u.CacheWriteTokens - r.recorded.CacheWriteTokens,
			})
		}
		return false
	}
	return !r.missing && t.Usage != (llm.Usage{}) && t.Reason != harness.ReasonModelError && t.Reason != harness.ReasonAbortedStreaming
}
