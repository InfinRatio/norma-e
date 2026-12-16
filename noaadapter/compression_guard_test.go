package noaadapter

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/noa"
	"github.com/InfinRatio/norma-e/tool"
)

// Exercise the actual query loop with in-memory replies only.
func TestCompressionPauseIsRequestScoped(t *testing.T) {
	s, msgs := pressureSession(t)
	c := &Compactor{sess: s}
	in := harness.QueryInput{Messages: msgs, Tools: tool.NewRegistry(newCompressTool(s), tool.NewRead()), Compactor: c, NonStreaming: true, MaxTurns: 6, WorkingDir: t.TempDir()}
	calls := 0
	limit := s.Config().MaxCompressAttempts
	respond := func(_ context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
		calls++
		names := map[string]bool{}
		for _, schema := range req.Tools {
			names[schema.Name] = true
		}
		if !names["Read"] || names[noa.CompressToolName] != (calls <= limit) {
			t.Fatalf("request %d tools: %v", calls, names)
		}
		if calls <= limit {
			return assistantWith(toolUse(fmt.Sprintf("c%d", calls), noa.CompressToolName, `{"content":[{"startId":"m09000","endId":"m09001","summary":"An unknown range cannot be compressed. This summary is long enough."}]}`)), "tool_use", llm.Usage{}, nil
		}
		if viewHasNudge(req.Messages) || !strings.Contains(req.Messages[len(req.Messages)-1].Text(), "Compression paused") {
			t.Fatal("missing pause guidance")
		}
		return assistantWith(llm.TextBlock("done")), "end_turn", llm.Usage{}, nil
	}
	var term *harness.Terminal
	for ev, err := range harness.Query(t.Context(), in, harness.QueryDeps{CallModelSync: respond}) {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Kind == harness.KindResult {
			term = ev.Terminal
		}
	}
	if term == nil || term.Reason != harness.ReasonCompleted || term.Text != "done" || calls != limit+1 {
		t.Fatalf("did not return to task after %d requests", calls)
	}
	s.View(append(term.Messages, userText("next task")))
	if len(c.SuppressedTools()) != 0 {
		t.Fatal("new task did not restore compression")
	}
}

func TestCompressionUsageBelongsToRequest(t *testing.T) {
	s, msgs := pressureSession(t)
	c := &Compactor{sess: s}
	s.View(msgs)
	before := s.projectedTokens
	panel := compressRange(t, s, "compress", "m00001", "m00008")
	after := s.projectedTokens
	if before-after < noa.ViableRangeMinTokens || !strings.Contains(panel, fmt.Sprintf("%s → %s tokens (~%s reclaimed)", noa.FormatTokens(before), noa.FormatTokens(after), noa.FormatTokens(before-after))) {
		t.Fatalf("unexpected panel %s", panel)
	}
	c.Pre(t.Context(), msgs, 999999)
	s.View(msgs)
	if ladderTokens(s) != after {
		t.Fatalf("old usage leaked through: %d want %d", ladderTokens(s), after)
	}
	c.Pre(t.Context(), msgs, 999998)
	s.View(msgs)
	if ladderTokens(s) != 999998 {
		t.Fatal("current usage ignored")
	}
}

func TestHiddenCompressionDropsOnlyItsOwnThinking(t *testing.T) {
	s, msgs := pressureSession(t)
	for _, id := range []string{"old", "recent", "latest"} {
		msgs = append(msgs, assistantWith(llm.ContentBlock{Type: llm.BlockThinking, Thinking: id, Signature: "signed-" + id}, toolUse(id, noa.CompressToolName, "{}")), toolResult(id, "failed"))
	}
	seen := ""
	for _, m := range s.View(msgs) {
		for _, b := range m.Content {
			if b.Type == llm.BlockThinking {
				seen += b.Signature
			}
		}
	}
	if seen != "signed-recentsigned-latest" {
		t.Fatalf("retained thinking: %q", seen)
	}
}

func TestGrowingSummaryIsNotARecovery(t *testing.T) {
	s := edgeSession(t)
	s.cfg.Compress.MinCompressRange = 0
	s.cfg.PreserveRecentTokens = 0
	s.cfg.PreserveRecentMessages = 0
	msgs := []llm.Message{userText("old"), assistantWith(llm.TextBlock("tiny")), userText("current")}
	s.View(msgs)
	panel := compressRange(t, s, "grow", "m00001", "m00002")
	if !strings.Contains(panel, " added)") || s.attempts != 1 || len(s.State().Blocks) != 1 {
		t.Fatalf("growth not accounted: %s", panel)
	}
	s.View(append(msgs, assistantWith(toolUse("grow", noa.CompressToolName, "{}")), toolResult("grow", panel)))
	if s.stalled != 1 {
		t.Fatal("growing summary reset the pause counter")
	}
}

func TestProductiveCompressionCanContinue(t *testing.T) {
	s, msgs := pressureSession(t)
	s.cfg.ModelContextLimit = 200000 // keep this fixture below emergency truncation
	s.View(msgs)
	for i := 0; i <= s.Config().MaxCompressAttempts; i++ {
		id := fmt.Sprintf("good%d", i)
		start := refOfCore(t, s, msgs, func(m noa.CoreMessage) bool {
			return m.ContentType == noa.CTToolCall && m.ToolCallID == fmt.Sprintf("t%c", 'a'+i)
		})
		end := refOfCore(t, s, msgs, func(m noa.CoreMessage) bool {
			return m.ContentType == noa.CTToolResult && m.ToolCallID == fmt.Sprintf("t%c", 'a'+i)
		})
		panel := compressRange(t, s, id, start, end)
		msgs = append(msgs, assistantWith(toolUse(id, noa.CompressToolName, "{}")), toolResult(id, panel))
		s.View(msgs)
		if s.stalled != 0 || len(s.State().Blocks) != i+1 {
			t.Fatalf("productive sequence interrupted at %d: %s", i, panel)
		}
	}
}
