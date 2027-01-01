package compaction

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/llm"
)

func TestSummaryOverridesGeneration(t *testing.T) {
	for _, sync := range []bool{false, true} {
		for _, format := range []llm.Format{llm.FormatAnthropic, llm.FormatOpenAI} {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				data, _ := io.ReadAll(r.Body)
				raw := string(data)
				for _, key := range []string{`"budget_tokens":`, `"effort":`, `"reasoning_effort":`, `"reasoning_content":`, "private-plan"} {
					if strings.Contains(raw, key) {
						t.Error(raw)
					}
				}
				if format == llm.FormatOpenAI {
					if !strings.Contains(raw, `"enable_thinking":false`) || strings.Contains(raw, `"thinking":`) {
						t.Error(raw)
					}
					if sync {
						fmt.Fprint(w, `{"choices":[{"message":{"content":"Useful summary text"},"finish_reason":"stop"}]}`)
					} else {
						fmt.Fprint(w, `data: {"choices":[{"delta":{"content":"Useful summary text"},"finish_reason":"stop"}]}

data: [DONE]

`)
					}
				} else {
					if !strings.Contains(raw, `"type":"disabled"`) {
						t.Error(raw)
					}
					if sync {
						fmt.Fprint(w, `{"content":[{"type":"text","text":"Useful summary text"}],"stop_reason":"end_turn"}`)
					} else {
						fmt.Fprint(w, `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Useful summary text"}}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}

data: {"type":"message_stop"}

`)
					}
				}
			}))
			budget := 1024
			p, err := llm.NewProvider(llm.Config{Format: format, BaseURL: srv.URL, APIKey: "fake", Model: "demo", ThinkingType: "enabled", ReasoningEffort: "low", ThinkingBudget: &budget, ChatThinkingField: llm.ChatEnableThinking})
			if err != nil {
				t.Fatal(err)
			}
			got, err := ProviderSummarizer(p, 2048, sync)(t.Context(), []llm.Message{llm.UserText("go"), {Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockThinking, Thinking: "private-plan", Signature: "sig"}, llm.TextBlock("answer")}}})
			srv.Close()
			if err != nil || !strings.Contains(got, "Useful summary") {
				t.Fatal(format, sync, err, got)
			}
		}
	}
}
