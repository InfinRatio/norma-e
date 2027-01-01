package coordinator

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/hook"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/subagent"
	"github.com/InfinRatio/norma-e/tool"
	"github.com/InfinRatio/norma-e/transcript"
)

type runProvider struct{ echoProvider }

func (p *runProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		if len(req.Messages) == 1 {
			if !yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolName: "Probe", ToolID: "same"}, nil) {
				return
			}
			if !yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: "{}"}, nil) {
				return
			}
		} else if !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "done"}, nil) {
			return
		}
		if yield(llm.StreamEvent{Type: llm.SEMessageDelta, Usage: llm.Usage{InputTokens: 10, OutputTokens: 2}}, nil) {
			yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
		}
	}
}

func TestIdenticalWorkerRuns(t *testing.T) {
	for _, entry := range []string{"parallel", "agent"} {
		t.Run(entry, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			ctx = transcript.WithSessionID(ctx, "parent")
			store := transcript.NewStore(t.TempDir())
			dirs := []string{t.TempDir(), t.TempDir()}
			var stops sync.Map
			var arrived atomic.Int32
			ready := make(chan struct{})
			var mu sync.Mutex
			events := map[string][]hook.Event{}
			resultsSeen := map[string]int{}
			finals := map[string]subagent.RunResult{}
			cleaned := map[string]bool{}
			hooks := hook.NewRegistry()
			for _, kind := range []hook.EventType{hook.SubagentStart, hook.PreToolUse, hook.PostToolUse} {
				hooks.On(kind, func(ctx context.Context, e hook.Event) hook.Result {
					info, ok := subagent.RunFromContext(ctx)
					if !ok || info.RunID == "" || info.RunID != e.RunID || e.TaskIndex != info.TaskIndex || e.SessionID != info.SessionID || info.ParentToolUseID != e.ParentToolUseID || e.AgentType != "worker" || (kind != hook.SubagentStart && e.ToolUseID != "same") {
						t.Errorf("identity mismatch %+v %+v", info, e)
					}
					mu.Lock()
					defer mu.Unlock()
					if cleaned[e.RunID] {
						t.Error("late hook")
					}
					events[e.RunID] = append(events[e.RunID], e)
					return hook.Result{}
				})
			}
			slot := func(i subagent.RunInfo) int {
				if entry == "parallel" {
					return i.TaskIndex
				}
				if i.ParentToolUseID == "a" {
					return 0
				}
				if i.ParentToolUseID != "b" {
					t.Error(i)
				}
				return 1
			}
			probe := tool.Build(tool.Spec{Name: "Probe", Schema: map[string]any{"type": "object"}, ReadOnly: func(json.RawMessage) bool { return true },
				Run: func(ctx context.Context, _ json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
					info, _ := subagent.RunFromContext(ctx)
					if dirs[slot(info)] != tc.WorkingDir {
						t.Error("wrong directory", tc.WorkingDir)
					}
					if arrived.Add(1) == 2 {
						close(ready)
					}
					select {
					case <-ready:
					case <-ctx.Done():
						return tool.Result{}, ctx.Err()
					}
					if slot(info) == 0 {
						stop, _ := stops.Load(info.RunID)
						stop.(context.CancelFunc)()
						<-ctx.Done()
					}
					return tool.Text("ok"), nil
				}})
			c := Config{WorkerTools: tool.NewRegistry(probe), Hooks: hooks, Transcript: store, PermissionMode: permission.ModePlan, ConcurrentDelegation: true,
				Runs: subagent.RunCallbacks{
					OnStart: func(_ context.Context, i subagent.RunInfo, stop context.CancelFunc) { stops.Store(i.RunID, stop) },
					Resolve: func(_ context.Context, i subagent.RunInfo) (subagent.RunOptions, error) {
						return subagent.RunOptions{WorkingDir: dirs[slot(i)], Provider: &runProvider{}, Cleanup: func() { mu.Lock(); defer mu.Unlock(); cleaned[i.RunID] = true }}, nil
					},
					OnEvent: func(_ context.Context, i subagent.RunInfo, e harness.Event) {
						if e.Kind == harness.KindResult {
							t.Error("duplicate terminal")
						}
						if e.Kind == harness.KindToolResult {
							mu.Lock()
							resultsSeen[i.RunID]++
							mu.Unlock()
						}
					},
					OnFinish: func(_ context.Context, r subagent.RunResult) {
						mu.Lock()
						defer mu.Unlock()
						if _, ok := finals[r.RunID]; ok || !cleaned[r.RunID] {
							t.Error("finish order", r)
						}
						finals[r.RunID] = r
					},
				}}
			if entry == "parallel" {
				results := c.RunParallel(ctx, []string{"same", "same"})
				for i, r := range results {
					if r.Run.TaskIndex != i || r.Run.RunID == "" || r.Run.Output != r.Output || (r.Err != nil) != (i == 0) {
						t.Error(r)
					}
				}
			} else {
				parentHooks := hook.NewRegistry()
				parentIDs := map[string]bool{}
				parentHooks.On(hook.PostToolUse, func(_ context.Context, e hook.Event) hook.Result {
					mu.Lock()
					defer mu.Unlock()
					parentIDs[e.ToolUseID] = e.IsError
					return hook.Result{}
				})
				deps := harness.QueryDeps{CallModelSync: func(_ context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
					msg := llm.Message{Role: llm.RoleAssistant}
					if len(req.Messages) > 0 {
						msg.Content = []llm.ContentBlock{llm.TextBlock("parent done")}
						return msg, "end_turn", llm.Usage{}, nil
					}
					for _, id := range []string{"a", "b"} {
						msg.Content = append(msg.Content, llm.ContentBlock{Type: llm.BlockToolUse, Name: "Agent", ID: id, Input: json.RawMessage(`{"agent_type":"worker","prompt":"same"}`)})
					}
					return msg, "tool_use", llm.Usage{}, nil
				}}
				in := harness.QueryInput{NonStreaming: true, Tools: tool.NewRegistry(c.AgentTool()), Hooks: parentHooks, PermissionMode: permission.ModePlan, MaxConcurrency: 2, WaitForTools: true}
				for e, err := range harness.Query(ctx, in, deps) {
					if err != nil || e.Terminal != nil && e.Terminal.Reason != harness.ReasonCompleted {
						t.Fatal(err, e.Terminal)
					}
				}
				if len(parentIDs) != 2 || !parentIDs["a"] || parentIDs["b"] {
					t.Fatal(parentIDs)
				}
			}
			mu.Lock()
			defer mu.Unlock()
			if len(finals) != 2 || len(events) != 2 || ctx.Err() != nil {
				t.Fatal(finals, events, ctx.Err())
			}
			for id, r := range finals {
				if resultsSeen[id] != 1 || len(events[id]) != 3 || !r.UsageKnown || r.TranscriptErr != nil || r.SessionID != "parent" {
					t.Fatal(r, events[id])
				}
				records, err := store.Load(store.AgentPath("parent", id))
				_, u := transcript.Messages(records)
				if err != nil || u != r.Usage || records[0].AgentID != id {
					t.Fatal(err, u, r)
				}
				if slot(r.RunInfo) == 0 {
					if !errors.Is(r.Err, context.Canceled) || r.Reason != harness.ReasonAbortedTools || u.InputTokens != 10 {
						t.Fatal(r)
					}
				} else if r.Err != nil || r.Output != "done" || u.InputTokens != 20 || u.OutputTokens != 4 {
					t.Fatal(r)
				}
			}
		})
	}
}
