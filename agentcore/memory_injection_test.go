package agentcore

import (
	"context"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/memory"
	"github.com/InfinRatio/norma-e/tool"
	"github.com/InfinRatio/norma-e/transcript"
)

func TestMemoryProjectionResume(t *testing.T) {
	for _, dedup := range []bool{false, true} {
		store := memory.NewStore(t.TempDir())
		const fact = "UNIQUE_FACT_123"
		if err := store.Save(memory.Memory{Name: "project", Type: memory.TypeProject, Content: fact}); err != nil {
			t.Fatal(err)
		}
		count := func(msgs []llm.Message) int {
			n := 0
			for _, m := range msgs {
				n += strings.Count(m.Text(), fact)
			}
			return n
		}
		calls := 0
		opts := Options{DisableBackgroundTasks: true, Tools: []tool.CoreTool{}, Transcript: transcript.NewStore(t.TempDir()), Memory: &MemoryOptions{Store: store, AutoInject: true, Deduplicate: dedup}, NonStreaming: true,
			Deps: harness.QueryDeps{CallModelSync: func(_ context.Context, r llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
				calls++
				want := calls
				if dedup {
					want = 1
				}
				if n := count(r.Messages); n != want {
					t.Fatalf("dedup=%t got %d facts, want %d", dedup, n, want)
				}
				return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("done")}}, "end_turn", llm.Usage{}, nil
			}}}
		s := NewSession(opts)
		drainPrompt(t, s, "project")
		drainPrompt(t, s, "project")
		sid := s.SessionID()
		s.Close()
		resumed := NewSession(opts)
		if err := resumed.Resume(sid); err != nil {
			t.Fatal(err)
		}
		drainPrompt(t, resumed, "project")
		if calls != 3 || count(resumed.Messages()) != 3 {
			t.Fatal("stored history lost")
		}
		resumed.Close()
	}
}
