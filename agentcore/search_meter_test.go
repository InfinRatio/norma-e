package agentcore

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/InfinRatio/norma-e/compaction"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/subagent"
	"github.com/InfinRatio/norma-e/tool"
)

func TestSessionDeepSeekMeter(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		fmt.Fprint(w, searchUsageFixture)
	}))
	defer srv.Close()
	for _, total := range []int64{1123, 1124} {
		m, err := llm.NewTokenMeter(map[string]llm.TokenLimit{"search": {Total: total, MaxInput: 100}})
		if err != nil {
			t.Fatal(err)
		}
		s := NewSession(Options{DisableBackgroundTasks: true, Tools: []tool.CoreTool{}, EnableWebSearch: true, WebSearchBackend: "deepseek", DeepSeekSearchBaseURL: srv.URL, DeepSeekSearchAPIKey: "fake", DeepSeekSearchModel: "search", DeepSeekMeter: m})
		defer s.Close()
		search, ok := s.registry.Get("web_search")
		if !ok {
			t.Fatal("missing search")
		}
		res, err := search.Call(t.Context(), []byte(`{"query":"fixture"}`), nil)
		if err != nil || res.IsError != (total == 1123) {
			t.Fatal(err, res.Flatten())
		}
		snapshot, err := m.Snapshot()
		u := snapshot["search"]
		if err != nil || calls.Load() != int32(total-1123) || u.Reserved != 0 || (total == 1124 && (u.Attempts != 1 || u.Confirmed != 1 || u.InputTokens != 10 || u.OutputTokens != 5)) {
			t.Fatal(calls.Load(), u, err)
		}
	}
}

const searchUsageFixture = `data: {"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":1}}}
data: {"type":"content_block_start","content_block":{"type":"web_search_tool_result","content":[{"url":"https://first.invalid"}]}}
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}
data: {"type":"message_stop"}
`

func TestSharedMeterAcrossSessionSummaryWorkerAndSearch(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if strings.HasSuffix(r.URL.Path, "/messages") {
			fmt.Fprint(w, searchUsageFixture)
			return
		}
		fmt.Fprint(w, `data: {"choices":[{"delta":{"content":"Local test result"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":4}}}

data: [DONE]

`)
	}))
	defer srv.Close()
	meter, err := llm.NewTokenMeter(map[string]llm.TokenLimit{"shared": {Total: 100000, MaxInput: 10000}})
	if err != nil {
		t.Fatal(err)
	}
	p, err := llm.NewProvider(llm.Config{Format: llm.FormatOpenAI, Model: "shared", APIKey: "test", BaseURL: srv.URL, Meter: meter})
	if err != nil {
		t.Fatal(err)
	}
	s := NewSession(Options{Provider: p, DisableBackgroundTasks: true, Tools: []tool.CoreTool{}, EnableWebSearch: true, WebSearchBackend: "deepseek", DeepSeekSearchBaseURL: srv.URL, DeepSeekSearchAPIKey: "test", DeepSeekSearchModel: "shared", DeepSeekMeter: meter})
	defer s.Close()
	drainPrompt(t, s, "session")
	if _, err := compaction.ProviderSummarizer(p, 2048, false)(t.Context(), s.Messages()); err != nil {
		t.Fatal(err)
	}
	child := subagent.RunDetailed(t.Context(), subagent.Config{Provider: p, Agents: map[string]subagent.Definition{"worker": {}}}, "worker", "child", "", -1)
	if child.Err != nil || !child.UsageKnown || child.Usage.InputTokens != 7 {
		t.Fatal(child)
	}
	search, ok := s.registry.Get("web_search")
	if !ok {
		t.Fatal("missing web_search")
	}
	res, err := search.Call(t.Context(), []byte(`{"query":"fixture"}`), nil)
	if err != nil || res.IsError {
		t.Fatal(err, res)
	}
	totals, err := meter.Snapshot()
	want := llm.TokenUsage{Attempts: 4, Confirmed: 4, InputTokens: 31, OutputTokens: 11, CacheReadTokens: 12}
	if err != nil || totals["shared"] != want || calls.Load() != 4 || s.Usage().InputTokens != 7 {
		t.Fatal(totals, err, calls.Load(), s.Usage())
	}
}
