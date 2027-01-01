// Package subagent lets the agent delegate to isolated child agents (FR-09).
// A subagent reuses the same harness loop with its own prompt, tool subset, and
// permission mode, giving context isolation. It is exposed to the parent as an
// "Agent" CoreTool; recursion is bounded by a depth guard carried on the
// context.
package subagent

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"time"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/tool"
	"github.com/InfinRatio/norma-e/transcript"
)

// Definition configures a named subagent (FR-09.1).
type Definition struct {
	Description    string          // shown to the parent model in the Agent tool prompt
	Prompt         []string        // the subagent's system prompt
	Tools          []string        // tool names it may use (empty = inherit all)
	PermissionMode permission.Mode // its permission mode (default: parent's)
	// Concurrent opts a read-only agent into parallel dispatch. Its provider,
	// tools and hooks must support concurrent calls.
	Concurrent bool
	MaxTurns   int
	// Optional per-child model/loop settings. Zero retains harness defaults.
	MaxTokens      int
	Temperature    *float64
	MaxDuration    time.Duration
	MaxConcurrency int
	NonStreaming   bool
}

// Config wires the Agent tool.
type Config struct {
	Provider    llm.Provider
	ParentTools *tool.Registry
	Agents      map[string]Definition
	MaxDepth    int // default 3
	// PermissionCeiling is an additional host policy for every named definition.
	PermissionCeiling permission.Mode
	CanUseTool        permission.CanUseTool
	Hooks             harness.HookRunner
	// Transcript, when non-nil, persists each subagent run to its own sidechain
	// file under the parent session (whose id is read from the context). Subagent
	// tokens are recorded there, separate from the parent's totals.
	Transcript *transcript.Store
	// Runs optionally resolves and observes individual child executions.
	Runs RunCallbacks
}

type ctxKey int

const depthKey ctxKey = 0

func depth(ctx context.Context) int {
	v, _ := ctx.Value(depthKey).(int)
	return v
}

// NewTool builds the "Agent" CoreTool that dispatches to a named subagent.
func NewTool(cfg Config) tool.CoreTool {
	if cfg.MaxDepth <= 0 {
		cfg.MaxDepth = 3
	}
	var names string
	for _, n := range slices.Sorted(maps.Keys(cfg.Agents)) {
		d := cfg.Agents[n]
		names += fmt.Sprintf("\n- %s: %s", n, d.Description)
	}
	type agentInput struct {
		AgentType string `json:"agent_type"`
		Prompt    string `json:"prompt"`
	}
	definition := func(input json.RawMessage) Definition {
		var in agentInput
		if json.Unmarshal(input, &in) != nil {
			return Definition{}
		}
		return cfg.Agents[in.AgentType]
	}
	return tool.Build(tool.Spec{
		Name:        "Agent",
		Description: "Delegates a self-contained sub-task to an isolated subagent that runs with its own prompt and tools, returning only its final answer. Use it to parallelize independent work or to keep large intermediate output out of the main context.",
		Prompt:      "Available agent_type values:" + names,
		Schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"agent_type": map[string]any{"type": "string", "description": "Which subagent to run."},
				"prompt":     map[string]any{"type": "string", "description": "The task for the subagent."},
			},
			"required": []any{"agent_type", "prompt"},
		},
		ReadOnly: func(input json.RawMessage) bool {
			return definition(input).PermissionMode == permission.ModePlan
		},
		Concurrent: func(input json.RawMessage) bool {
			def := definition(input)
			return def.PermissionMode == permission.ModePlan && def.Concurrent
		},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed() // the subagent's own tool calls are gated internally
		},
		Run: func(ctx context.Context, input json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
			var in agentInput
			if err := json.Unmarshal(input, &in); err != nil {
				return tool.Result{}, err
			}
			if depth(ctx) >= cfg.MaxDepth {
				return tool.Errorf(fmt.Sprintf("Error: subagent recursion depth %d exceeded", cfg.MaxDepth)), nil
			}
			def, ok := cfg.Agents[in.AgentType]
			if !ok {
				return tool.Errorf(fmt.Sprintf("Error: unknown agent_type %q", in.AgentType)), nil
			}
			result := run(ctx, cfg, def, in.AgentType, in.Prompt, tc.WorkingDir, tc.DeferredTools, tc.ToolUseID, -1)
			if result.Reason == ReasonSetupFailed {
				return tool.Errorf("Error: subagent setup failed"), nil
			}
			text, err := result.Output, result.Err
			if err != nil {
				return tool.Errorf("Error: subagent failed: " + err.Error()), nil
			}
			return tool.Text(text), nil
		},
	})
}

// Run executes the named agent from cfg.Agents to completion and returns its
// final text. It is the programmatic entry point (the Agent tool uses the same
// machinery); callers like the coordinator use it to fan out work directly.
func Run(ctx context.Context, cfg Config, agentType, prompt, workDir string) (string, error) {
	result := RunDetailed(ctx, cfg, agentType, prompt, workDir, -1)
	return result.Output, result.Err
}

// RunDetailed runs a named agent with a host task index (-1 if not indexed).
func RunDetailed(ctx context.Context, cfg Config, agentType, prompt, workDir string, index int) RunResult {
	if cfg.MaxDepth <= 0 {
		cfg.MaxDepth = 3
	}
	if depth(ctx) >= cfg.MaxDepth {
		return RunResult{Err: fmt.Errorf("subagent: recursion depth %d exceeded", cfg.MaxDepth), Reason: ReasonSetupFailed}
	}
	def, ok := cfg.Agents[agentType]
	if !ok {
		return RunResult{Err: fmt.Errorf("subagent: unknown agent_type %q", agentType)}
	}
	return run(ctx, cfg, def, agentType, prompt, workDir, nil, "", index)
}

func run(ctx context.Context, cfg Config, def Definition, agentType, prompt, workDir string, deferredTools []string, parentTool string, index int) (result RunResult) {
	info := newRunInfo(ctx, agentType, parentTool, index, cfg.Transcript != nil)
	result.RunInfo = info
	ctx = runContext(ctx, info)
	childCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	if cfg.Runs.OnFinish != nil {
		defer func() { cfg.Runs.OnFinish(childCtx, result) }()
	}
	if cfg.Runs.OnStart != nil {
		cfg.Runs.OnStart(childCtx, info, cancel)
	}
	if hs, ok := cfg.Hooks.(interface{ FireSubagentStart(context.Context, string) }); ok {
		hs.FireSubagentStart(childCtx, agentType)
	}
	var worker *WorkerOptions
	if childCtx.Err() == nil && cfg.Runs.Resolve != nil {
		resolved, err := cfg.Runs.Resolve(childCtx, info)
		if resolved.Cleanup != nil {
			defer resolved.Cleanup()
		}
		if err != nil {
			result.Reason, result.Err = ReasonSetupFailed, err
			if childCtx.Err() != nil {
				result.Reason, result.Err = harness.ReasonAbortedStreaming, childCtx.Err()
			}
			return
		}
		if resolved.Provider != nil {
			cfg.Provider = resolved.Provider
		}
		if resolved.WorkingDir != "" {
			workDir = resolved.WorkingDir
		}
		worker = resolved.Worker
	}
	if childCtx.Err() != nil {
		result.Reason, result.Err = harness.ReasonAbortedStreaming, childCtx.Err()
		return
	}
	if cfg.Provider == nil {
		result.Reason, result.Err = ReasonSetupFailed, fmt.Errorf("subagent: no provider")
		return
	}
	registry := filterTools(cfg.ParentTools, def.Tools)
	mode := def.PermissionMode
	var allowed, disallowed []string
	if parent, ok := permission.ParentContext(ctx); ok {
		allowed, disallowed = parent.Allowed, parent.Disallowed
		if mode == "" {
			mode = parent.Mode
		}
	}
	// The named definition remains an authority when a host resolves an
	// individual child's settings. Combine policy restrictions in the same
	// pipeline used for ordinary nested tool execution.
	if cfg.PermissionCeiling != "" {
		if !validMode(cfg.PermissionCeiling) {
			result.Reason, result.Err = ReasonSetupFailed, fmt.Errorf("subagent: invalid permission ceiling")
			return
		}
		childCtx = permission.WithParentPolicy(childCtx, permission.Context{
			Mode: cfg.PermissionCeiling, Allowed: allowed, Disallowed: disallowed,
		}, cfg.CanUseTool)
	}
	if worker != nil {
		baseMode := mode
		var err error
		registry, def, err = resolveWorker(registry, def, baseMode, worker)
		if err != nil {
			result.Reason, result.Err = ReasonSetupFailed, err
			return
		}
		if worker.PermissionMode != "" {
			// A resolved mode can narrow, but cannot bypass a read-only
			// role or the role's approval policy even outside AgentTool.
			childCtx = permission.WithParentPolicy(childCtx, permission.Context{
				Mode: baseMode, Allowed: allowed, Disallowed: disallowed,
			}, cfg.CanUseTool)
			mode = worker.PermissionMode
		}
	}
	// Retain the enclosing deferred-tool restriction for any surviving target.
	var deferred []string
	for _, name := range deferredTools {
		if _, ok := registry.Get(name); ok {
			deferred = append(deferred, name)
		}
	}
	seed := llm.UserText(prompt)
	in := harness.QueryInput{
		Provider:       cfg.Provider,
		WaitForTools:   cfg.Runs.active(),
		System:         def.Prompt,
		Messages:       []llm.Message{seed},
		Tools:          registry,
		DeferredTools:  deferred,
		MaxTurns:       def.MaxTurns,
		MaxTokens:      def.MaxTokens,
		Temperature:    def.Temperature,
		MaxDuration:    def.MaxDuration,
		MaxConcurrency: def.MaxConcurrency,
		NonStreaming:   def.NonStreaming,
		WorkingDir:     workDir,
		AgentID:        agentType,
		PermissionMode: mode,
		Allowed:        allowed,
		Disallowed:     disallowed,
		CanUseTool:     cfg.CanUseTool,
		Hooks:          cfg.Hooks,
	}
	rec := &runRecorder{}
	if cfg.Transcript != nil {
		rec.writer = cfg.Transcript.NewWriter(info.SessionID, info.RunID)
		rec.writer.RecordMessage(seed, llm.Usage{})
		defer func() { result.TranscriptErr = rec.writer.Err() }()
	}
	in.Recorder = rec
	for ev, err := range harness.Query(childCtx, in, harness.QueryDeps{}) {
		if err != nil {
			result.Reason, result.Err = harness.ReasonModelError, err
			return
		}
		if t := ev.Terminal; ev.Kind == harness.KindResult && t != nil {
			result.Output, result.Err, result.Reason = t.Text, t.CompletionError(), t.Reason
			result.Usage, result.Turns = t.Usage, t.Turns
			result.UsageKnown = rec.finalizeUsage(t)
			// A provider may stop yielding silently when its context is canceled.
			if t.Reason == harness.ReasonCompleted && childCtx.Err() != nil {
				result.Reason, result.Err, result.UsageKnown = harness.ReasonAbortedStreaming, childCtx.Err(), false
			}
		} else if cfg.Runs.OnEvent != nil {
			cfg.Runs.OnEvent(childCtx, info, ev)
		}
	}
	return
}

// filterTools returns a registry with only the named tools (all if names empty).
func filterTools(parent *tool.Registry, names []string) *tool.Registry {
	if parent == nil {
		return tool.NewRegistry()
	}
	if len(names) == 0 {
		return tool.NewRegistry(parent.List()...)
	}
	keep := map[string]bool{}
	for _, n := range names {
		keep[n] = true
	}
	var sel []tool.CoreTool
	for _, t := range parent.List() {
		if keep[t.Name()] {
			sel = append(sel, t)
		}
	}
	return tool.NewRegistry(sel...)
}
