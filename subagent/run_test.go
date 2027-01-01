package subagent

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/tool"
	"github.com/InfinRatio/norma-e/transcript"
)

func TestRunResolverIsolation(t *testing.T) {
	cfg := Config{Provider: fakeProvider{"fallback"}, Agents: map[string]Definition{"one": {}, "two": {}, "default": {}},
		Runs: RunCallbacks{Resolve: func(ctx context.Context, i RunInfo) (RunOptions, error) {
			if i.AgentType == "default" {
				return RunOptions{}, nil
			}
			return RunOptions{Provider: fakeProvider{i.AgentType}}, nil
		}}}
	for role, want := range map[string]string{"one": "one", "two": "two", "default": "fallback"} {
		t.Run(role, func(t *testing.T) {
			t.Parallel()
			r := RunDetailed(t.Context(), cfg, role, "same", "", -1)
			if r.Err != nil || r.Output != want || r.UsageKnown || r.RunID == "" {
				t.Fatal(r)
			}
		})
	}
}

func TestRunSetupFailure(t *testing.T) {
	failure := errors.New("private setup detail")
	cleaned, finished := 0, 0
	cfg := Config{Agents: map[string]Definition{"worker": {}}, Runs: RunCallbacks{
		Resolve: func(context.Context, RunInfo) (RunOptions, error) {
			return RunOptions{Cleanup: func() { cleaned++ }}, failure
		},
		OnFinish: func(ctx context.Context, r RunResult) {
			finished++
			if cleaned != 1 || !errors.Is(r.Err, failure) || r.Reason != ReasonSetupFailed || r.UsageKnown {
				t.Error(r)
			}
		},
	}}
	res, err := NewTool(cfg).Call(t.Context(), []byte(`{"agent_type":"worker","prompt":"same"}`), &tool.ToolContext{})
	if err != nil || !res.IsError || strings.Contains(res.Flatten(), failure.Error()) || finished != 1 || cleaned != 1 {
		t.Fatal(res, err, cleaned, finished)
	}
}

type partialProvider struct{ fakeProvider }

func (partialProvider) Stream(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		if yield(llm.StreamEvent{Type: llm.SEMessageStart, Usage: llm.Usage{InputTokens: 17}}, nil) {
			yield(llm.StreamEvent{}, errors.New("interrupted"))
		}
	}
}

func TestRunPartialUsage(t *testing.T) {
	store := transcript.NewStore(t.TempDir())
	cfg := Config{Provider: partialProvider{}, Transcript: store, Agents: map[string]Definition{"worker": {}}}
	r := RunDetailed(t.Context(), cfg, "worker", "prompt", "", -1)
	records, err := store.Load(store.AgentPath(r.SessionID, r.RunID))
	msgs, u := transcript.Messages(records)
	if err != nil || r.Err == nil || r.Reason != harness.ReasonModelError || r.TranscriptErr != nil || len(msgs) != 1 || u.InputTokens != 17 || r.Usage != u || r.UsageKnown {
		t.Fatal(r, u, msgs, err)
	}
}

func TestRunResolverPreservesApprovals(t *testing.T) {
	for _, mode := range []permission.Mode{permission.ModeDefault, permission.ModePlan} {
		var approved, executed string
		ctx := permission.WithParentPolicy(t.Context(), permission.Context{Mode: mode}, func(ctx context.Context, _ string, _ json.RawMessage, pc permission.Context) permission.Decision {
			info, _ := RunFromContext(ctx)
			approved = info.RunID
			if pc.WorkingDir != "host-dir" {
				t.Errorf("approval dir %q", pc.WorkingDir)
			}
			return permission.Allowed()
		})
		probe := tool.Build(tool.Spec{Name: "Read", Schema: map[string]any{"type": "object"},
			ReadOnly: func(json.RawMessage) bool { return false },
			Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
				return permission.AskUser("approve")
			},
			Run: func(ctx context.Context, _ json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
				info, _ := RunFromContext(ctx)
				executed = info.RunID
				return tool.Text("ok"), nil
			}})
		cfg := Config{ParentTools: tool.NewRegistry(probe), Agents: map[string]Definition{"worker": {PermissionMode: permission.ModeBypass, MaxTurns: 1}},
			Runs: RunCallbacks{Resolve: func(context.Context, RunInfo) (RunOptions, error) {
				return RunOptions{Provider: loopingProvider{}, WorkingDir: "host-dir"}, nil
			}}}
		r := RunDetailed(ctx, cfg, "worker", "test", "", -1)
		if mode == permission.ModePlan && (approved != "" || executed != "") || mode == permission.ModeDefault && (approved != r.RunID || executed != r.RunID) {
			t.Fatal(mode, r, approved, executed)
		}
	}
}
