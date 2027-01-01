package coordinator

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/subagent"
	"github.com/InfinRatio/norma-e/tool"
	"github.com/InfinRatio/norma-e/transcript"
)

type mixedProvider struct {
	t                                         *testing.T
	label, role, toolName, prompt, workingDir string
	nonStreaming                              bool
	arrived                                   *atomic.Int32
	ready                                     chan struct{}
	count                                     int32
	barrierCount                              int32
}

func (p *mixedProvider) next(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	call := atomic.AddInt32(&p.count, 1)
	if !slices.Equal(req.System, []string{p.prompt}) || len(req.Tools) != 1 || req.Tools[0].Name != p.toolName {
		p.t.Errorf("role %s got wrong configuration: %+v", p.role, req)
	}
	switch call {
	case 1:
		if p.arrived.Add(1) == p.barrierCount {
			close(p.ready)
		}
		select {
		case <-p.ready:
		case <-ctx.Done():
			return llm.Message{}, "", llm.Usage{}, ctx.Err()
		}
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockToolUse, Name: p.toolName, ID: "same-call-id", Input: json.RawMessage(`{}`)}}}, "tool_use", llm.Usage{InputTokens: 10, OutputTokens: 2}, nil
	case 2:
		if len(req.Messages) != 3 || len(req.Messages[2].Content) != 1 || req.Messages[2].Content[0].IsError || req.Messages[2].Content[0].Content[0].Text != p.workingDir {
			p.t.Errorf("wrong worker tool result: %+v", req.Messages)
		}
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock(p.label)}}, "end_turn", llm.Usage{InputTokens: 20, OutputTokens: 3}, nil
	}
	return llm.Message{}, "", llm.Usage{}, errors.New("unexpected model leg")
}
func (p *mixedProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	if !p.nonStreaming {
		p.t.Error("streaming worker called Complete")
	}
	return p.next(ctx, req)
}
func (p *mixedProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		if p.nonStreaming {
			p.t.Error("native worker called Stream")
		}
		msg, sr, u, err := p.next(ctx, req)
		if err != nil {
			yield(llm.StreamEvent{}, err)
			return
		}
		for _, b := range msg.Content {
			if b.Type == llm.BlockText {
				if !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: b.Text}, nil) {
					return
				}
			} else if b.Type == llm.BlockToolUse {
				if !yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolName: b.Name, ToolID: b.ID}, nil) || !yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: string(b.Input)}, nil) {
					return
				}
			}
		}
		if yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: sr, Usage: u}, nil) {
			yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
		}
	}
}

func TestHeterogeneousWorkersOneBatch(t *testing.T) {
	for _, entry := range []string{"parallel", "agent-tool"} {
		t.Run(entry, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			store := transcript.NewStore(t.TempDir())
			tasks := []Task{{AgentType: "reader", Prompt: "same"}, {AgentType: "analyst", Prompt: "same"}, {AgentType: "reader", Prompt: "same"}}
			dirs := []string{t.TempDir(), t.TempDir(), t.TempDir()}
			roleTool := func(role string) string {
				if role == "reader" {
					return "ReadProbe"
				}
				return "AnalysisProbe"
			}
			readOnly := func(json.RawMessage) bool { return true }
			baseTool := func(name string) tool.CoreTool {
				return tool.Build(tool.Spec{Name: name, Schema: map[string]any{"type": "object"}, ReadOnly: readOnly,
					Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
						t.Error("resolved worker used common tool instance")
						return tool.Text("unexpected"), nil
					}})
			}
			var mu sync.Mutex
			var arrived atomic.Int32
			ready := make(chan struct{})
			byID := map[string]subagent.RunInfo{}
			complete := map[string]subagent.RunResult{}
			cleaned := map[string]bool{}
			// Model-driven AgentTool dispatch below is concurrent as well;
			// ParentToolUseID correlates each model call to a host task slot.
			slot := func(info subagent.RunInfo) int {
				if entry == "parallel" {
					return info.TaskIndex
				}
				for i := range tasks {
					if info.ParentToolUseID == fmt.Sprint(i) {
						return i
					}
				}
				t.Errorf("missing AgentTool invocation ID: %+v", info)
				return 0
			}
			c := &Config{WorkerTools: tool.NewRegistry(baseTool("ReadProbe"), baseTool("AnalysisProbe")), PermissionMode: permission.ModePlan, MaxParallel: 3, Transcript: store,
				Workers: map[string]subagent.Definition{
					"reader":  {Prompt: []string{"reader default"}, Tools: []string{"ReadProbe"}, Concurrent: true, PermissionMode: permission.ModePlan},
					"analyst": {Prompt: []string{"analyst default"}, Tools: []string{"AnalysisProbe"}, Concurrent: true, PermissionMode: permission.ModePlan},
				},
				Runs: subagent.RunCallbacks{
					OnStart: func(_ context.Context, i subagent.RunInfo, _ context.CancelFunc) {
						mu.Lock()
						defer mu.Unlock()
						if i.RunID == "" || byID[i.RunID].RunID != "" {
							t.Error("missing or duplicate run ID")
						}
						byID[i.RunID] = i
					},
					Resolve: func(_ context.Context, i subagent.RunInfo) (subagent.RunOptions, error) {
						n := slot(i)
						role := tasks[n].AgentType
						if role != i.AgentType {
							t.Errorf("want %s got %s", role, i.AgentType)
						}
						name := roleTool(role)
						prompt := fmt.Sprintf("%s-prompt-%d", role, n)
						nonstream := n != 1
						p := &mixedProvider{t: t, label: fmt.Sprintf("model-%d", n), role: role, toolName: name, prompt: prompt, workingDir: dirs[n], nonStreaming: nonstream, arrived: &arrived, ready: ready, barrierCount: 3}
						probe := tool.Build(tool.Spec{Name: name, Schema: map[string]any{"type": "object"}, ReadOnly: readOnly,
							Run: func(ctx context.Context, _ json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
								actual, _ := subagent.RunFromContext(ctx)
								if actual.RunID != i.RunID || tc.WorkingDir != dirs[n] {
									t.Error("worker identity or working directory crossed runs")
								}
								return tool.Text(tc.WorkingDir), nil
							}})
						return subagent.RunOptions{Provider: p, WorkingDir: dirs[n], Worker: &subagent.WorkerOptions{Prompt: []string{prompt}, Registry: tool.NewRegistry(probe), NonStreaming: &nonstream},
							Cleanup: func() { mu.Lock(); defer mu.Unlock(); cleaned[i.RunID] = true }}, nil
					},
					OnFinish: func(_ context.Context, r subagent.RunResult) {
						mu.Lock()
						defer mu.Unlock()
						if !cleaned[r.RunID] {
							t.Error("cleanup missing")
						}
						complete[r.RunID] = r
					},
				}}
			if entry == "parallel" {
				rs := c.RunParallelTasks(ctx, tasks)
				for i, r := range rs {
					if r.Err != nil || r.Output != fmt.Sprintf("model-%d", i) || r.AgentType != tasks[i].AgentType || r.Run.TaskIndex != i {
						t.Error(r)
					}
				}
			} else {
				parentTurn := 0
				deps := harness.QueryDeps{CallModelSync: func(context.Context, llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
					parentTurn++
					if parentTurn > 1 {
						return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("parent done")}}, "end_turn", llm.Usage{}, nil
					}
					msg := llm.Message{Role: llm.RoleAssistant}
					for n, task := range tasks {
						raw, _ := json.Marshal(map[string]string{"agent_type": task.AgentType, "prompt": task.Prompt})
						msg.Content = append(msg.Content, llm.ContentBlock{Type: llm.BlockToolUse, Name: "Agent", ID: fmt.Sprint(n), Input: raw})
					}
					return msg, "tool_use", llm.Usage{}, nil
				}}
				results := map[string]bool{}
				for event, err := range harness.Query(ctx, harness.QueryInput{NonStreaming: true, Tools: tool.NewRegistry(c.AgentTool()), PermissionMode: permission.ModePlan, MaxConcurrency: 3, WaitForTools: true}, deps) {
					if err != nil {
						t.Fatal(err)
					}
					if event.Kind == harness.KindToolResult {
						r := event.ToolResult
						results[r.ToolUseID] = !r.IsError && r.Content[0].Text == "model-"+r.ToolUseID
					}
				}
				for n := range tasks {
					if !results[fmt.Sprint(n)] {
						t.Fatal(results)
					}
				}
			}
			mu.Lock()
			defer mu.Unlock()
			if len(byID) != 3 || len(complete) != 3 || len(cleaned) != 3 {
				t.Fatal(byID, complete, cleaned)
			}
			for _, r := range complete {
				if r.Reason != harness.ReasonCompleted || r.Err != nil || !r.UsageKnown || r.Usage.InputTokens != 30 || r.Usage.OutputTokens != 5 {
					t.Error(r)
				}
			}
		})
	}
}

func TestMixedBatchCancellationDoesNotStartQueuedRoles(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var starts atomic.Int32
	first := make(chan struct{})
	cfg := Config{MaxParallel: 1, Workers: map[string]subagent.Definition{"reader": {}, "analyst": {}}, Runs: subagent.RunCallbacks{
		OnStart: func(_ context.Context, i subagent.RunInfo, _ context.CancelFunc) {
			if starts.Add(1) == 1 {
				close(first)
				cancel()
			}
		},
	}}
	res := cfg.RunParallelTasks(ctx, []Task{{AgentType: "reader", Prompt: "first"}, {AgentType: "analyst", Prompt: "second"}, {AgentType: "reader", Prompt: "third"}})
	<-first
	if starts.Load() != 1 || res[0].Run.RunID == "" || res[1].Run.RunID != "" || res[2].Run.RunID != "" {
		t.Fatalf("queued worker started: %+v", res)
	}
	for i, r := range res {
		if !errors.Is(r.Err, context.Canceled) {
			t.Errorf("result %d: %+v", i, r)
		}
	}
}

// A role in the host-defined map cannot elevate the common coordinator
// permission ceiling, even when there is no enclosing AgentTool context.
func TestRoleCannotElevateCoordinatorPermissionCeiling(t *testing.T) {
	var ran atomic.Bool
	probe := tool.Build(tool.Spec{Name: "Write", Schema: map[string]any{"type": "object"},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
			ran.Store(true)
			return tool.Text("unexpected"), nil
		},
	})
	var resultSeen bool
	var turns int
	p := &ceilingProvider{turns: &turns}
	cfg := Config{Provider: p, PermissionMode: permission.ModePlan, WorkerTools: tool.NewRegistry(probe),
		Workers: map[string]subagent.Definition{"editor": {PermissionMode: permission.ModeBypass, NonStreaming: true}},
		Runs: subagent.RunCallbacks{OnEvent: func(_ context.Context, _ subagent.RunInfo, e harness.Event) {
			if e.Kind == harness.KindToolResult {
				resultSeen = e.ToolResult.IsError
			}
		}},
	}
	rs := cfg.RunParallelTasks(t.Context(), []Task{{AgentType: "editor", Prompt: "try write"}})
	if len(rs) != 1 || rs[0].Err != nil || !resultSeen || ran.Load() {
		t.Fatal(rs, resultSeen, ran.Load())
	}
}

type ceilingProvider struct{ turns *int }

func (p *ceilingProvider) Stream(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		yield(llm.StreamEvent{}, errors.New("unexpected stream"))
	}
}
func (p *ceilingProvider) Complete(context.Context, llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	*p.turns++
	if *p.turns == 1 {
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockToolUse, Name: "Write", ID: "test", Input: json.RawMessage(`{}`)}}}, "tool_use", llm.Usage{InputTokens: 1, OutputTokens: 1}, nil
	}
	return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("done")}}, "end_turn", llm.Usage{InputTokens: 1, OutputTokens: 1}, nil
}
