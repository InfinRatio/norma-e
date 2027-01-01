package subagent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"

	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/tool"
)

func validMode(mode permission.Mode) bool {
	switch mode {
	case permission.ModeDefault, permission.ModeAcceptEdits, permission.ModeBypass,
		permission.ModePlan, permission.ModeDontAsk, permission.ModeAuto:
		return true
	}
	return false
}

// A zero value inherits the base bound. A positive override cannot expand an
// already-constrained role. Generic over int and time.Duration.
func narrowLimit[T ~int | ~int64](base, override T) T {
	if override <= 0 || (base > 0 && base < override) {
		return base
	}
	return override
}

func resolveWorker(base *tool.Registry, def Definition, mode permission.Mode, opts *WorkerOptions) (*tool.Registry, Definition, error) {
	if opts.PermissionMode != "" && !validMode(opts.PermissionMode) {
		return nil, def, fmt.Errorf("subagent: invalid worker permission mode")
	}
	if opts.MaxTurns < 0 || opts.MaxTokens < 0 || opts.MaxDuration < 0 || opts.MaxConcurrency < 0 {
		return nil, def, fmt.Errorf("subagent: worker limits must be nonnegative")
	}
	if opts.Prompt != nil {
		def.Prompt = append([]string(nil), opts.Prompt...)
	}
	def.MaxTurns = narrowLimit(def.MaxTurns, opts.MaxTurns)
	def.MaxTokens = narrowLimit(def.MaxTokens, opts.MaxTokens)
	def.MaxDuration = narrowLimit(def.MaxDuration, opts.MaxDuration)
	def.MaxConcurrency = narrowLimit(def.MaxConcurrency, opts.MaxConcurrency)
	if opts.Temperature != nil {
		value := *opts.Temperature
		def.Temperature = &value
	}
	if opts.NonStreaming != nil {
		def.NonStreaming = *opts.NonStreaming
	}

	// The named definition's filtered registry is the outer capability set.
	// Worker-provided instances are useful for per-run state, but their names
	// must already be authorized and they must not replace the outer checks.
	registry := base
	if opts.Registry != nil || opts.PermissionMode != "" && opts.PermissionMode != mode {
		source := opts.Registry
		if source == nil {
			// Even an ordinary parent instance must keep its named role's
			// mode-sensitive checks when the resolver selects another mode.
			source = base
		}
		registry = tool.NewRegistry()
		for _, replacement := range source.List() {
			original, exists := base.Get(replacement.Name())
			if !exists {
				return nil, def, fmt.Errorf("subagent: tool %q is not available in the named definition", replacement.Name())
			}
			registry.Add(restrictedTool{CoreTool: replacement, ceiling: original, mode: mode})
		}
	}
	if opts.Tools != nil {
		selected := tool.NewRegistry()
		for _, name := range opts.Tools {
			t, exists := registry.Get(name)
			if !exists {
				return nil, def, fmt.Errorf("subagent: tool %q is not available in the resolved registry", name)
			}
			selected.Add(t)
		}
		registry = selected
	}
	return registry, def, nil
}

type restrictedTool struct {
	tool.CoreTool
	ceiling tool.CoreTool
	mode    permission.Mode
}

func (t restrictedTool) IsReadOnly(in json.RawMessage) bool {
	return t.ceiling.IsReadOnly(in) && t.CoreTool.IsReadOnly(in)
}

func (t restrictedTool) IsConcurrencySafe(in json.RawMessage) bool {
	return t.ceiling.IsConcurrencySafe(in) && t.CoreTool.IsConcurrencySafe(in)
}

func acceptsRawInput(t tool.CoreTool) bool {
	r, ok := t.(interface{ AcceptsRawInput() bool })
	return ok && r.AcceptsRawInput()
}

func (t restrictedTool) AcceptsRawInput() bool {
	return acceptsRawInput(t.ceiling) && acceptsRawInput(t.CoreTool)
}

func (t restrictedTool) CheckPermissions(ctx context.Context, in json.RawMessage, pc permission.Context) permission.Decision {
	// In addition to the replacement's model-visible schema, require the
	// original input contract. A trusted host may narrow it, not broaden it.
	if !acceptsRawInput(t.ceiling) {
		if len(in) > 0 && !json.Valid(in) {
			return permission.Denied("invalid arguments for parent tool")
		}
		if err := tool.ValidateInput(t.ceiling.InputSchema(), in); err != nil {
			return permission.Denied("arguments violate the parent tool schema")
		}
	}
	ceilingContext := pc
	ceilingContext.Mode = t.mode
	base := t.ceiling.CheckPermissions(ctx, bytes.Clone(in), ceilingContext)
	if base.Behavior == permission.Deny {
		return base
	}
	child := t.CoreTool.CheckPermissions(ctx, bytes.Clone(in), pc)
	if child.Behavior == permission.Deny {
		return child
	}
	// The permission pipeline can short-circuit an Allow and omit argument
	// rewrites under certain modes. Never let a resolved mode bypass a
	// parent-required normalization, even if the child returns the same
	// rewrite. Model/host must submit the canonical arguments instead.
	if len(base.UpdatedInput) > 0 && !bytes.Equal(base.UpdatedInput, in) {
		return permission.Denied("worker tool must satisfy parent argument rewrite")
	}
	if base.Behavior != permission.Allow {
		base.Behavior = permission.Ask
		return base
	}
	return child
}
