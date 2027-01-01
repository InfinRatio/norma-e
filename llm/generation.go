package llm

// ChatThinkingField selects the Chat Completions switch used by a gateway.
type ChatThinkingField string

// ChatEnableThinking emits enable_thinking instead of the default thinking.type.
const ChatEnableThinking ChatThinkingField = "enable_thinking"

type generation struct {
	mode, effort string
	topP         *float64
	budget       *int
}

// Resolve per call. Never rewrite a shared config or request history.
func (c Config) generation(r CompletionRequest) generation {
	g := generation{c.ThinkingType, c.ReasoningEffort, c.TopP, c.ThinkingBudget}
	if r.TopP != nil {
		g.topP = r.TopP
	}
	if r.Thinking != "" {
		g.mode = r.Thinking
	}
	if r.ReasoningEffort != nil {
		g.effort = *r.ReasoningEffort
	}
	if r.ThinkingBudget != nil {
		g.budget = r.ThinkingBudget
	}
	if g.mode == "disabled" {
		g.effort = ""
	}
	if g.mode != "enabled" {
		g.budget = nil
	}
	return g
}
