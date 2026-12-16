package tool

import (
	"errors"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/llm"
)

func TestDeepSeekSearchMeter(t *testing.T) {
	m, err := llm.NewTokenMeter(map[string]llm.TokenLimit{"search": {Total: 1124, MaxInput: 100}})
	if err != nil {
		t.Fatal(err)
	}
	a, err := m.Reserve("search", 1024)
	if err != nil {
		t.Fatal(err)
	}
	data := `data: {"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":1}}}
data: {"type":"content_block_start","content_block":{"type":"web_search_tool_result","content":[{"url":"https://first.invalid"},{"url":"https://other.invalid"}]}}
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}
data: {"type":"message_stop"}
`
	res, err := readSearchStream(strings.NewReader(data), 1, a)
	if err != nil || len(res) != 1 {
		t.Fatalf("%+v %v", res, err)
	}
	s, err := m.Snapshot()
	if err != nil || s["search"].InputTokens != 10 || s["search"].OutputTokens != 5 || s["search"].Reserved != 0 {
		t.Fatalf("%+v %v", s, err)
	}
	p := &deepseekProvider{model: "search", meter: m, endpoint: "https://fixture.invalid"}
	// No HTTP client. A refused attempt must stop before calling it.
	if _, err = p.Search(t.Context(), "test", 1); !errors.Is(err, llm.ErrTokenBudget) {
		t.Fatal(err)
	}
}
