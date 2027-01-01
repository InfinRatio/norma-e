package llm

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestGenerationHistory(t *testing.T) {
	history := []Message{UserText("start"), {Role: RoleAssistant, Content: []ContentBlock{
		{Type: BlockThinking, Thinking: "private-plan", Signature: "signed-plan"}, TextBlock("visible"),
		{Type: BlockToolUse, Name: "probe", ID: "probe-1", Input: json.RawMessage(`{}`)}}},
		{Role: RoleUser, Content: []ContentBlock{ToolResultText("probe-1", "reply", false)}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: BlockToolUse, Name: "probe", ID: "probe-2", Input: json.RawMessage(`{}`)}}},
		{Role: RoleUser, Content: []ContentBlock{ToolResultText("probe-2", "reply", false)}}}
	before, _ := json.Marshal(history)
	budget := 1024
	for _, mode := range []string{"disabled", "enabled"} {
		cfg := Config{ThinkingType: mode, ReasoningEffort: "low", ThinkingBudget: &budget}
		for _, override := range []string{"", "disabled", "enabled"} {
			enabled := override == "enabled" || override == "" && mode == "enabled"
			for _, stream := range []bool{false, true} {
				req := CompletionRequest{Messages: history, Thinking: override, MaxTokens: 2048}
				for _, format := range []Format{FormatAnthropic, FormatOpenAI} {
					build := (&anthropicProvider{cfg}).buildBody
					if format == FormatOpenAI {
						build = (&openaiProvider{cfg}).buildBody
					}
					data, err := build(req, stream)
					raw := string(data)
					if err != nil || !strings.Contains(raw, "visible") || !strings.Contains(raw, "probe-2") || !strings.Contains(raw, "reply") {
						t.Fatal(err, raw)
					}
					keys := []string{"private-plan", "reasoning_effort", "reasoning_content"}
					if format == FormatAnthropic {
						keys = []string{"private-plan", "signed-plan", "output_config", `"budget_tokens":1024`}
					}
					for _, k := range keys {
						if strings.Contains(raw, k) != enabled {
							t.Fatal(k, mode, override, raw)
						}
					}
				}
			}
		}
	}
	after, _ := json.Marshal(history)
	if string(before) != string(after) {
		t.Fatal("mutated history")
	}
}

func TestGenerationOverrides(t *testing.T) {
	cfg := Config{ThinkingType: "enabled", ReasoningEffort: "high", ChatThinkingField: ChatEnableThinking}
	builders := []func(CompletionRequest, bool) ([]byte, error){(&openaiProvider{cfg}).buildBody, (&anthropicProvider{cfg}).buildBody, (&openaiResponsesProvider{cfg}).buildBody, (&geminiProvider{cfg, "gemini-2.5-flash"}).buildBody}
	for _, build := range builders {
		for _, mode := range []string{"disabled", "enabled", ""} {
			t.Run(mode, func(t *testing.T) {
				t.Parallel()
				low, zero := "low", 0.0
				req := CompletionRequest{Messages: []Message{UserText("hello")}, Thinking: mode}
				if mode != "" {
					req.TopP = &zero
					req.ReasoningEffort = &low
				}
				data, err := build(req, false)
				if err != nil {
					t.Fatal(err)
				}
				raw := string(data)
				if (strings.Contains(raw, `"top_p":0`) || strings.Contains(raw, `"topP":0`)) != (mode != "") {
					t.Fatal(raw)
				}
				if strings.Contains(strings.ToLower(raw), `"low"`) != (mode == "enabled") || strings.Contains(strings.ToLower(raw), `"high"`) != (mode == "") {
					t.Fatal(raw)
				}
				if strings.Contains(raw, "enable_thinking") && (strings.Contains(raw, `"thinking":`) || strings.Contains(raw, `"enable_thinking":false`) != (mode == "disabled")) {
					t.Fatal(raw)
				}
			})
		}
	}
}

func TestGenerationBudgetAndEffortPrecedence(t *testing.T) {
	defaultBudget, override, cap := 1024, 1536, 2048
	empty := ""
	p := anthropicProvider{Config{ThinkingType: "enabled", ReasoningEffort: "high", ThinkingBudget: &defaultBudget}}
	req := CompletionRequest{MaxTokens: cap, ReasoningEffort: &empty, ThinkingBudget: &override}
	data, err := p.buildBody(req, true)
	if err != nil || !strings.Contains(string(data), `"budget_tokens":1536`) || strings.Contains(string(data), "output_config") {
		t.Fatal(err, string(data))
	}
	req.ThinkingBudget = &cap
	if _, err := p.buildBody(req, true); err == nil {
		t.Fatal("budget must leave space for output")
	}
	req.Thinking = "disabled"
	data, err = p.buildBody(req, true)
	if err != nil || strings.Contains(string(data), "budget_tokens") {
		t.Fatal(err, string(data))
	}
}
