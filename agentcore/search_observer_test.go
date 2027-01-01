package agentcore

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/InfinRatio/norma-e/internal/runmeta"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/subagent"
	"github.com/InfinRatio/norma-e/tool"
	"github.com/InfinRatio/norma-e/transcript"
)

func TestSessionAndChildModelSearchObservation(t *testing.T) {
	var agentCalls, searchCalls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/search") {
			searchCalls.Add(1)
			fmt.Fprint(w, searchUsageFixture)
			return
		}
		if agentCalls.Add(1)%2 == 1 {
			fmt.Fprint(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"search-id","type":"function","function":{"name":"web_search","arguments":"{\"query\":\"fixture\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":2}}

data: [DONE]

`)
		} else {
			fmt.Fprint(w, `data: {"choices":[{"delta":{"content":"Local test result"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2}}

data: [DONE]

`)
		}
	}))
	defer server.Close()
	meter, err := llm.NewTokenMeter(nil)
	if err != nil {
		t.Fatal(err)
	}
	provider, err := llm.NewProvider(llm.Config{Format: llm.FormatOpenAI, Model: "agent", APIKey: "fake", BaseURL: server.URL + "/agent", Meter: meter})
	if err != nil {
		t.Fatal(err)
	}
	observations := make(chan tool.ModelSearchResult, 4)
	observer := &tool.ModelSearchObserver{OnFinish: func(_ctx context.Context, result tool.ModelSearchResult) error {
		observations <- result
		return nil
	}}
	session := NewSession(Options{Provider: provider, DisableBackgroundTasks: true, Tools: []tool.CoreTool{},
		PermissionMode: permission.ModeBypass, EnableWebSearch: true, WebSearchBackend: "deepseek",
		DeepSeekSearchBaseURL: server.URL + "/search", DeepSeekSearchAPIKey: "fake", DeepSeekSearchModel: "search",
		DeepSeekMeter: meter, DeepSeekObserver: observer,
	})
	defer session.Close()
	drainPrompt(t, session, "search root")
	if len(observations) != 1 {
		t.Fatalf("root observation missing: %d", len(observations))
	}
	root := <-observations
	if root.RunID == "" || root.SessionID != session.SessionID() || root.ToolUseID != "search-id" || root.ParentRunID != "" || root.AgentType != "" || root.TaskIndex != -1 || !root.UsageKnown || root.Usage.InputTokens != 10 || root.Usage.OutputTokens != 5 {
		t.Fatal(root)
	}
	search, ok := session.registry.Get("web_search")
	if !ok {
		t.Fatal("missing web_search")
	}
	parentContext := runmeta.WithRun(transcript.WithSessionID(t.Context(), session.SessionID()), runmeta.Info{RunID: root.RunID, SessionID: session.SessionID(), TaskIndex: -1})
	child := subagent.RunDetailed(parentContext, subagent.Config{
		Provider: provider, ParentTools: tool.NewRegistry(search),
		Agents: map[string]subagent.Definition{"worker": {Tools: []string{"web_search"}, PermissionMode: permission.ModeBypass}},
	}, "worker", "search child", "", 3)
	if child.Err != nil || len(observations) != 1 {
		t.Fatal(child, len(observations))
	}
	observed := <-observations
	if observed.RunID != child.RunID || observed.ParentRunID != root.RunID || observed.SessionID != session.SessionID() || observed.ToolUseID != "search-id" || observed.AgentType != "worker" || observed.TaskIndex != 3 || observed.ID == root.ID || !observed.UsageKnown || observed.Usage.InputTokens != 10 || observed.Usage.OutputTokens != 5 {
		t.Fatal(observed, child)
	}
	totals, err := meter.Snapshot()
	if err != nil || agentCalls.Load() != 4 || searchCalls.Load() != 2 || totals["agent"].Attempts != 4 || totals["agent"].InputTokens != 28 || totals["search"].Attempts != 2 || totals["search"].Confirmed != 2 || totals["search"].InputTokens != 20 || totals["search"].OutputTokens != 10 || session.Usage().InputTokens != 14 || child.Usage.InputTokens != 14 {
		t.Fatal(totals, err, session.Usage(), child.Usage)
	}
}
