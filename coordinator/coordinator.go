// Package coordinator implements coordinator mode: a top-level agent that
// decomposes work and delegates each unit to isolated "worker" subagents
// instead of doing the work itself. It offers two paths:
// an LLM-driven one (expose AgentTool + SystemSegment so the model spawns
// workers via the Agent tool) and a programmatic one (RunParallel fans tasks
// out to workers concurrently and returns their results).
package coordinator

import (
	"context"
	"maps"
	"slices"
	"strings"
	"sync"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/subagent"
	"github.com/InfinRatio/norma-e/tool"
	"github.com/InfinRatio/norma-e/transcript"
)

// DefaultWorkerPrompt is the default system prompt for worker subagents.
const DefaultWorkerPrompt = `You are a worker agent spawned by a coordinator. Complete the task described in the prompt thoroughly and report back a concise summary of what you did and found.

Guidelines:
- Complete the task fully — don't leave it half-done, but don't gold-plate either.
- Use tools proactively: read files, search code, run commands, edit files.
- Be thorough in research: check multiple locations and naming conventions.
- For implementation: make targeted changes and run tests to verify.
- Report back with actionable findings — the coordinator will synthesize your results.
- If you hit errors, investigate and try to fix them before reporting failure.`

// Config configures coordinator mode.
type Config struct {
	Runs       subagent.RunCallbacks
	Transcript *transcript.Store
	Provider   llm.Provider
	// Workers adds named role definitions; the default "worker" remains
	// available unless its definition is explicitly overridden. All roles
	// are limited by WorkerTools and the common PermissionMode.
	Workers        map[string]subagent.Definition
	WorkerTools    *tool.Registry  // tools available to workers (e.g. the core toolset)
	WorkerPrompt   []string        // worker system prompt (default DefaultWorkerPrompt)
	PermissionMode permission.Mode // workers' permission mode (default acceptEdits)
	WorkingDir     string
	MaxTurns       int  // per-worker turn cap
	NonStreaming   bool // default worker uses Provider.Complete
	MaxDepth       int  // subagent recursion cap (default 3)
	MaxParallel    int  // bounded concurrency for RunParallel (default 4)
	// ConcurrentDelegation opts read-only Agent calls into the harness's
	// concurrent scheduler. The worker provider, tools and hooks must be safe.
	ConcurrentDelegation bool
	CanUseTool           permission.CanUseTool
	Hooks                harness.HookRunner
}

func (c *Config) workerPrompt() []string {
	if len(c.WorkerPrompt) > 0 {
		return c.WorkerPrompt
	}
	if c.mode() == permission.ModePlan {
		return []string{"You are a read-only worker. Investigate the assigned task using the available tools, then report your findings to the coordinator."}
	}
	return []string{DefaultWorkerPrompt}
}

func (c *Config) mode() permission.Mode {
	if c.PermissionMode != "" {
		return c.PermissionMode
	}
	return permission.ModeAcceptEdits
}

// subagentConfig wires the built-in role and any other host-defined roles.
// The coordinator's common permission mode always remains an upper bound.
func (c *Config) subagentConfig() subagent.Config {
	agents := map[string]subagent.Definition{
		"worker": {
			Description:    "Executes a research, implementation, or verification task autonomously and reports back.",
			Prompt:         c.workerPrompt(),
			PermissionMode: c.mode(),
			Concurrent:     c.ConcurrentDelegation,
			MaxTurns:       c.MaxTurns,
			NonStreaming:   c.NonStreaming,
		},
	}
	for name, def := range c.Workers {
		if def.PermissionMode == "" {
			def.PermissionMode = c.mode()
		}
		if def.Prompt == nil {
			if def.PermissionMode == permission.ModePlan && len(c.WorkerPrompt) == 0 {
				def.Prompt = []string{"You are a read-only worker. Investigate the assigned task using the available tools, then report your findings to the coordinator."}
			} else {
				def.Prompt = c.workerPrompt()
			}
		}
		if c.MaxTurns > 0 && (def.MaxTurns <= 0 || def.MaxTurns > c.MaxTurns) {
			def.MaxTurns = c.MaxTurns
		}
		agents[name] = def
	}
	return subagent.Config{
		Provider:          c.Provider,
		Runs:              c.Runs,
		Transcript:        c.Transcript,
		ParentTools:       c.WorkerTools,
		MaxDepth:          c.MaxDepth,
		PermissionCeiling: c.mode(),
		CanUseTool:        c.CanUseTool,
		Hooks:             c.Hooks,
		Agents:            agents,
	}
}

// AgentTool returns the Agent tool the coordinator LLM uses to spawn workers.
// Add it (and nothing else mutating) to the coordinator session's tools.
func (c *Config) AgentTool() tool.CoreTool {
	return subagent.NewTool(c.subagentConfig())
}

// SystemSegment returns coordinator guidance to append to the system prompt.
func (c *Config) SystemSegment() string {
	var names []string
	if c.WorkerTools != nil {
		for _, t := range c.WorkerTools.List() {
			names = append(names, t.Name())
		}
	}
	roles := slices.Sorted(maps.Keys(c.subagentConfig().Agents))
	return "# Coordinator mode\n" +
		"You orchestrate work by delegating to worker subagents — you do NOT implement directly. " +
		"Break the request into independent units and spawn a worker for each via the Agent tool " +
		"(agent_type: " + strings.Join(roles, ", ") + "), then synthesize their reports into a final answer. " +
		"Prefer parallel, independent units. Workers have these tools: " + strings.Join(names, ", ") + "."
}

// Task selects one named worker and provides its user prompt. An empty
// AgentType selects the built-in worker. WorkingDir overrides the coordinator
// default; the host resolver can still refine the per-run configuration.
type Task struct {
	AgentType  string
	Prompt     string
	WorkingDir string
}

func (t Task) role() string {
	if t.AgentType == "" {
		return "worker"
	}
	return t.AgentType
}

// Result is the outcome of one programmatic worker run.
type Result struct {
	// Run is zero for queued tasks canceled before dispatch.
	Run       subagent.RunResult
	Task      string
	AgentType string
	Output    string
	Err       error
}

// RunParallel retains the original uniform-role convenience API.
func (c *Config) RunParallel(ctx context.Context, tasks []string) []Result {
	mixed := make([]Task, len(tasks))
	for i, prompt := range tasks {
		mixed[i] = Task{Prompt: prompt}
	}
	return c.RunParallelTasks(ctx, mixed)
}

// RunParallelTasks fans heterogeneous worker roles/tasks out with one shared
// concurrency limit, returning results in original task order. Each started
// worker has its own RunInfo.TaskIndex for host resolution/callbacks.
func (c *Config) RunParallelTasks(ctx context.Context, tasks []Task) []Result {
	cfg := c.subagentConfig()
	if cfg.Transcript != nil && transcript.SessionIDFrom(ctx) == "" {
		ctx = transcript.WithSessionID(ctx, transcript.NewSessionID())
	}
	results := make([]Result, len(tasks))
	limit := c.MaxParallel
	if limit <= 0 {
		limit = 4
	}
	sem := make(chan struct{}, limit)
	var wg sync.WaitGroup
	cancelPending := func(start int) {
		for j, pending := range tasks[start:] {
			results[start+j] = Result{Task: pending.Prompt, AgentType: pending.role(), Err: ctx.Err()}
		}
		wg.Wait()
	}
	for i, task := range tasks {
		select {
		case sem <- struct{}{}:
		case <-ctx.Done():
			cancelPending(i)
			return results
		}
		// If both the semaphore and cancellation were ready, the select
		// could otherwise dispatch a queued task after cancellation.
		if ctx.Err() != nil {
			<-sem
			cancelPending(i)
			return results
		}
		wg.Add(1)
		go func(i int, task Task) {
			defer wg.Done()
			defer func() { <-sem }()
			dir := task.WorkingDir
			if dir == "" {
				dir = c.WorkingDir
			}
			run := subagent.RunDetailed(ctx, cfg, task.role(), task.Prompt, dir, i)
			results[i] = Result{Run: run, Task: task.Prompt, AgentType: task.role(), Output: run.Output, Err: run.Err}
		}(i, task)
	}
	wg.Wait()
	return results
}
