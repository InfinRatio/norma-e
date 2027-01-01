package subagent

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/tool"
	"github.com/InfinRatio/norma-e/transcript"
)

func boolPtr(v bool) *bool { return &v }

type nativeWorkerProvider struct {
	t     *testing.T
	calls int
}

func (p *nativeWorkerProvider) Stream(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.t.Error("native non-streaming worker called Stream")
	return func(yield func(llm.StreamEvent, error) bool) {
		yield(llm.StreamEvent{}, errors.New("unexpected stream"))
	}
}

var workerToolCalls = []llm.ContentBlock{
	{Type: llm.BlockThinking, Thinking: "first", Signature: "opaque-thinking"},
	{Type: llm.BlockToolUse, ID: "left", Name: "Probe", Input: json.RawMessage(`{"value":"left"}`), ThoughtSignature: "opaque-left"},
	{Type: llm.BlockToolUse, ID: "right", Name: "Probe", Input: json.RawMessage(`{"value":"right"}`), ThoughtSignature: "opaque-right"},
}

func (p *nativeWorkerProvider) Complete(_ context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	p.calls++
	if !slices.Equal(req.System, []string{"resolved worker"}) || len(req.Tools) != 1 || req.Tools[0].Name != "Probe" ||
		req.MaxTokens != 23 || req.Temperature == nil || *req.Temperature != 0.3 {
		p.t.Errorf("worker options not propagated: %+v", req)
	}
	switch p.calls {
	case 1:
		return llm.Message{Role: llm.RoleAssistant, Content: workerToolCalls}, "tool_use", llm.Usage{InputTokens: 10, OutputTokens: 3}, nil
	case 2:
		if len(req.Messages) != 3 || !reflect.DeepEqual(req.Messages[1].Content, workerToolCalls) {
			p.t.Errorf("opaque reasoning/tool arguments lost on replay: %+v", req.Messages)
		}
		if len(req.Messages) == 3 {
			got := map[string]string{}
			for _, b := range req.Messages[2].Content {
				if b.IsError || b.Type != llm.BlockToolResult {
					p.t.Errorf("unexpected tool result: %+v", b)
					continue
				}
				got[b.ToolUseID] = b.Content[0].Text
			}
			if !reflect.DeepEqual(got, map[string]string{"left": "isolated left", "right": "isolated right"}) {
				p.t.Errorf("parallel tool arguments/results mismatched: %+v", got)
			}
		}
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("native worker done")}}, "end_turn", llm.Usage{InputTokens: 20, OutputTokens: 5}, nil
	default:
		p.t.Error("unexpected extra model call")
		return llm.Message{}, "", llm.Usage{}, errors.New("too many turns")
	}
}

func TestResolvedWorkerNativeNonStreaming(t *testing.T) {
	for _, entry := range []string{"programmatic", "agent"} {
		t.Run(entry, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			dir := t.TempDir()
			store := transcript.NewStore(t.TempDir())
			var arrived atomic.Int32
			ready := make(chan struct{})
			schema := map[string]any{"type": "object", "properties": map[string]any{"value": map[string]any{"type": "string"}}, "required": []string{"value"}}
			readOnly := func(json.RawMessage) bool { return true }
			base := tool.Build(tool.Spec{Name: "Probe", Schema: schema, ReadOnly: readOnly, Concurrent: readOnly,
				Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
					t.Error("ran shared base tool instead of isolated instance")
					return tool.Errorf("wrong instance"), nil
				}})
			replacement := tool.Build(tool.Spec{Name: "Probe", Schema: schema, ReadOnly: readOnly, Concurrent: readOnly,
				Run: func(ctx context.Context, in json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
					if tc.WorkingDir != dir {
						t.Errorf("working dir = %q", tc.WorkingDir)
					}
					var args struct{ Value string }
					if err := json.Unmarshal(in, &args); err != nil {
						return tool.Result{}, err
					}
					if arrived.Add(1) == 2 {
						close(ready)
					}
					select {
					case <-ready:
					case <-ctx.Done():
						return tool.Result{}, ctx.Err()
					}
					return tool.Text("isolated " + args.Value), nil
				}})
			provider := &nativeWorkerProvider{t: t}
			var events []harness.Event
			var finished RunResult
			var cleaned bool
			temp := 0.3
			cfg := Config{ParentTools: tool.NewRegistry(base, tool.NewWrite()), Transcript: store,
				Agents: map[string]Definition{"reader": {Prompt: []string{"base prompt"}, Tools: []string{"Probe"}, PermissionMode: permission.ModePlan, MaxTokens: 23, MaxConcurrency: 2}},
				Runs: RunCallbacks{
					Resolve: func(_ context.Context, i RunInfo) (RunOptions, error) {
						if i.RunID == "" || i.AgentType != "reader" {
							t.Errorf("bad resolver identity: %+v", i)
						}
						return RunOptions{Provider: provider, WorkingDir: dir, Cleanup: func() { cleaned = true },
							Worker: &WorkerOptions{Prompt: []string{"resolved worker"}, Tools: []string{"Probe"}, Registry: tool.NewRegistry(replacement), PermissionMode: permission.ModeBypass,
								NonStreaming: boolPtr(true), Temperature: &temp, MaxTokens: 100, MaxConcurrency: 5}}, nil
					},
					OnEvent: func(_ context.Context, _ RunInfo, ev harness.Event) { events = append(events, ev) },
					OnFinish: func(_ context.Context, r RunResult) {
						if !cleaned {
							t.Error("finish before cleanup")
						}
						finished = r
					},
				}}
			if entry == "agent" {
				res, err := NewTool(cfg).Call(ctx, []byte(`{"agent_type":"reader","prompt":"probe"}`), &tool.ToolContext{ToolUseID: "parent-call"})
				if err != nil || res.IsError || res.Flatten() != "native worker done" || finished.ParentToolUseID != "parent-call" {
					t.Fatalf("AgentTool failed: %+v %v %+v", res, err, finished)
				}
			} else {
				r := RunDetailed(ctx, cfg, "reader", "probe", "", 4)
				if r.Err != nil || r.TaskIndex != 4 {
					t.Fatal(r)
				}
			}
			if provider.calls != 2 || arrived.Load() != 2 || finished.Err != nil || finished.Reason != harness.ReasonCompleted ||
				!finished.UsageKnown || finished.Usage.InputTokens != 30 || finished.Usage.OutputTokens != 8 || finished.TranscriptErr != nil {
				t.Fatalf("native result: %+v calls=%d tool=%d", finished, provider.calls, arrived.Load())
			}
			var uses, results, usages int
			for _, e := range events {
				switch e.Kind {
				case harness.KindToolUse:
					uses++
				case harness.KindToolResult:
					results++
				case harness.KindUsage:
					usages++
				case harness.KindResult:
					t.Error("terminal event duplicated")
				}
			}
			if uses != 2 || results != 2 || usages != 2 {
				t.Fatalf("missing events: uses=%d results=%d usages=%d", uses, results, usages)
			}
			recs, err := store.Load(store.AgentPath(finished.SessionID, finished.RunID))
			msgs, u := transcript.Messages(recs)
			if err != nil || u != finished.Usage || len(msgs) != 4 || !reflect.DeepEqual(msgs[1].Content, workerToolCalls) {
				t.Fatalf("transcript mismatch: %v %+v %+v", err, u, msgs)
			}
		})
	}
}

type oneCallProvider struct {
	t               *testing.T
	name            string
	wantTools       []string
	calls           int
	terminalResults []llm.ContentBlock
}

func (p *oneCallProvider) Stream(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.t.Error("unexpected stream")
	return func(yield func(llm.StreamEvent, error) bool) {
		yield(llm.StreamEvent{}, errors.New("unexpected stream"))
	}
}

func (p *oneCallProvider) Complete(_ context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	p.calls++
	var tools []string
	for _, t := range req.Tools {
		tools = append(tools, t.Name)
	}
	if !slices.Equal(tools, p.wantTools) {
		p.t.Errorf("tool set: got %v want %v", tools, p.wantTools)
	}
	if p.calls == 1 {
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{
			{Type: llm.BlockToolUse, Name: p.name, ID: "call", Input: json.RawMessage(`{}`)},
		}}, "tool_use", llm.Usage{InputTokens: 2, OutputTokens: 1}, nil
	}
	if len(req.Messages) >= 3 {
		p.terminalResults = req.Messages[2].Content
	}
	return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("done")}}, "end_turn", llm.Usage{InputTokens: 3, OutputTokens: 1}, nil
}

func TestResolvedWorkerCannotBroadenRole(t *testing.T) {
	for _, test := range []string{"role", "parent-deny", "original-tool-policy", "original-mode-policy", "parent-rewrite", "empty-subset", "outside-registry", "outside-names"} {
		t.Run(test, func(t *testing.T) {
			var ran atomic.Bool
			var cleaned bool
			schema := map[string]any{"type": "object"}
			base := tool.Build(tool.Spec{Name: "Probe", Schema: schema,
				ReadOnly: func(json.RawMessage) bool { return test != "role" },
				Permissions: func(_ context.Context, _ json.RawMessage, pc permission.Context) permission.Decision {
					if test == "original-mode-policy" && pc.Mode == permission.ModePlan {
						return permission.Denied("named mode-sensitive policy")
					}
					if test == "parent-rewrite" {
						return permission.Decision{Behavior: permission.Allow, UpdatedInput: json.RawMessage(`{"canonical":true}`)}
					}
					if test == "original-tool-policy" {
						return permission.Denied("parent policy")
					}
					return permission.Allowed()
				},
				Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
					ran.Store(true)
					return tool.Text("unexpected"), nil
				}})
			replacement := tool.Build(tool.Spec{Name: "Probe", Schema: schema, ReadOnly: func(json.RawMessage) bool { return true },
				Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
					return permission.Allowed()
				},
				Run: func(context.Context, json.RawMessage, *tool.ToolContext) (tool.Result, error) {
					ran.Store(true)
					return tool.Text("unexpected"), nil
				}})
			prov := &oneCallProvider{t: t, name: "Probe", wantTools: []string{"Probe"}}
			ctx := t.Context()
			if test == "parent-deny" {
				ctx = permission.WithParentPolicy(ctx, permission.Context{Mode: permission.ModeBypass, Disallowed: []string{"Probe"}, Allowed: []string{"*"}}, nil)
			}
			opts := &WorkerOptions{Registry: tool.NewRegistry(replacement), NonStreaming: boolPtr(true), PermissionMode: permission.ModeBypass}
			if test == "original-mode-policy" || test == "parent-rewrite" {
				opts.Registry = nil // same capability, resolved mode must not erase its base check
			}
			if test == "empty-subset" {
				opts.Tools = []string{}
				prov.wantTools = nil
			}
			if test == "outside-registry" {
				opts.Registry.Add(tool.NewWrite())
			}
			if test == "outside-names" {
				opts.Tools = []string{"Write"}
			}
			r := RunDetailed(ctx, Config{Provider: prov, ParentTools: tool.NewRegistry(base, tool.NewWrite()),
				Agents: map[string]Definition{"reader": {Tools: []string{"Probe"}, PermissionMode: permission.ModePlan}},
				Runs: RunCallbacks{Resolve: func(context.Context, RunInfo) (RunOptions, error) {
					return RunOptions{Worker: opts, Cleanup: func() { cleaned = true }}, nil
				}}}, "reader", "probe", "", 0)
			if !cleaned || ran.Load() {
				t.Fatal("cleanup failed or forbidden capability executed", r)
			}
			if strings.HasPrefix(test, "outside-") {
				if r.Reason != ReasonSetupFailed || r.Err == nil || prov.calls != 0 {
					t.Fatal(r)
				}
			} else if r.Err != nil || len(prov.terminalResults) != 1 || !prov.terminalResults[0].IsError {
				t.Fatalf("expected denied/synthetic tool result: %+v %+v", r, prov.terminalResults)
			}
		})
	}
}

// A Complete implementation can report partial input on an interrupted call.
// Its usage must not vanish, but it is never a successful settlement record.
type partialCompleteProvider struct{ fakeProvider }

func (partialCompleteProvider) Complete(context.Context, llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	return llm.Message{}, "", llm.Usage{InputTokens: 17}, errors.New("partial non-stream failure")
}

func TestWorkerPartialNonStreamingUsage(t *testing.T) {
	store := transcript.NewStore(t.TempDir())
	r := RunDetailed(t.Context(), Config{Provider: partialCompleteProvider{}, Transcript: store, Agents: map[string]Definition{"worker": {NonStreaming: true}}},
		"worker", "prompt", "", -1)
	recs, err := store.Load(store.AgentPath(r.SessionID, r.RunID))
	_, u := transcript.Messages(recs)
	if err != nil || r.Err == nil || r.Reason != harness.ReasonModelError || r.UsageKnown || r.Usage.InputTokens != 17 || u != r.Usage {
		t.Fatalf("partial usage lost: %+v %+v %v", r, u, err)
	}
}

// Independent same-role native workers can cancel one child without canceling
// a peer. Callbacks run exactly once and cleanup follows the active Complete.
type cancelCompleteProvider struct {
	ready    chan struct{}
	released chan struct{}
	mu       *sync.Mutex
	canceled *bool
}

func (p cancelCompleteProvider) Stream(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		yield(llm.StreamEvent{}, errors.New("unexpected stream"))
	}
}
func (p cancelCompleteProvider) Complete(ctx context.Context, _ llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	close(p.ready)
	<-ctx.Done()
	p.mu.Lock()
	*p.canceled = true
	p.mu.Unlock()
	close(p.released)
	return llm.Message{}, "", llm.Usage{}, ctx.Err()
}

func TestNativeWorkerCancellationCleanup(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	ready, released := make(chan struct{}), make(chan struct{})
	var mu sync.Mutex
	var canceled, cleaned bool
	stop := make(chan context.CancelFunc, 1)
	cfg := Config{Agents: map[string]Definition{"worker": {NonStreaming: true}}, Runs: RunCallbacks{
		OnStart: func(_ context.Context, _ RunInfo, c context.CancelFunc) { stop <- c },
		Resolve: func(context.Context, RunInfo) (RunOptions, error) {
			return RunOptions{Provider: cancelCompleteProvider{ready, released, &mu, &canceled}, Cleanup: func() {
				select {
				case <-released:
				default:
					t.Error("cleanup before Complete returned")
				}
				mu.Lock()
				defer mu.Unlock()
				cleaned = true
			}}, nil
		},
		OnFinish: func(_ context.Context, r RunResult) {
			mu.Lock()
			defer mu.Unlock()
			if !canceled || !cleaned || !errors.Is(r.Err, context.Canceled) {
				t.Error(r, canceled, cleaned)
			}
		},
	}}
	result := make(chan RunResult, 1)
	go func() { result <- RunDetailed(ctx, cfg, "worker", "prompt", "", 0) }()
	select {
	case <-ready:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	(<-stop)()
	select {
	case r := <-result:
		if r.Err == nil {
			t.Fatal(r)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
}
