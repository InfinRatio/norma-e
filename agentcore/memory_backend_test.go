package agentcore

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/memory"
	"github.com/InfinRatio/norma-e/tool"
)

type testMemoryBackend struct {
	fact                         memory.Memory
	query                        string
	limit                        int
	searchErr, indexErr, saveErr error
}

func (b *testMemoryBackend) Search(ctx context.Context, query string, limit int) ([]memory.Memory, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	b.query, b.limit = query, limit
	return []memory.Memory{b.fact}, b.searchErr
}

func (b *testMemoryBackend) SaveMemory(ctx context.Context, m memory.Memory) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if b.saveErr != nil {
		return b.saveErr
	}
	b.fact = m
	return nil
}

func (b *testMemoryBackend) MemoryIndex(ctx context.Context) (string, error) {
	return b.fact.Description, b.indexErr
}

func callMemory(t *testing.T, s *Session, ctx context.Context, name, input string) tool.Result {
	t.Helper()
	ct, ok := s.registry.Get(name)
	if !ok {
		t.Fatalf("missing %s", name)
	}
	r, err := ct.Call(ctx, []byte(input), nil)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

const saveFact = `{"name":"Deploy","content":"from agent","description":"deploy instructions","type":"project"}`

func TestMemoryBackendSharedAuthority(t *testing.T) {
	b := &testMemoryBackend{}
	cfg := &MemoryOptions{Backend: b, AutoInject: true, MaxInject: 2, IncludeIndexInPrompt: true, Deduplicate: true}
	calls := 0
	s := NewSession(Options{DisableBackgroundTasks: true, Tools: []tool.CoreTool{}, Memory: cfg, NonStreaming: true,
		Deps: harness.QueryDeps{CallModelSync: func(_ context.Context, r llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
			calls++
			if !strings.Contains(strings.Join(r.System, "\n"), memory.RenderIndex(b.fact.Description)) ||
				!strings.Contains(r.Messages[len(r.Messages)-1].Text(), b.fact.Content) || b.query != "deploy" || b.limit != 2 {
				t.Fatalf("wrong prompt: %+v backend=%+v", r, b)
			}
			return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("ok")}}, "end_turn", llm.Usage{}, nil
		}}})
	defer s.Close()
	cfg.Backend = &testMemoryBackend{} // Reusing options must not split reads from writes.
	if r := callMemory(t, s, t.Context(), "RecordMemory", saveFact); r.IsError || b.fact != (memory.Memory{Name: "Deploy", Content: "from agent", Description: "deploy instructions", Type: memory.TypeProject}) {
		t.Fatalf("record=%v backend=%+v", r, b)
	}
	drainPrompt(t, s, "deploy")
	b.fact.Content, b.fact.Description = "edited by UI", "new index entry"
	r := callMemory(t, s, t.Context(), "RecallMemory", `{"query":"deployment"}`)
	if r.IsError || !strings.Contains(r.Flatten(), b.fact.Content) || b.limit != 5 || b.query != "deployment" {
		t.Fatal(r, b)
	}
	drainPrompt(t, s, "deploy")
	if calls != 2 {
		t.Fatal(calls)
	}
}

func TestMemoryBackendErrors(t *testing.T) {
	secret := errors.New("private database detail")
	b := &testMemoryBackend{saveErr: secret, searchErr: secret}
	s := NewSession(Options{DisableBackgroundTasks: true, Tools: []tool.CoreTool{}, Memory: &MemoryOptions{Backend: b, AutoInject: true}})
	defer s.Close()
	for name, arg := range map[string]string{"RecordMemory": saveFact, "RecallMemory": `{"query":"test"}`} {
		r := callMemory(t, s, t.Context(), name, arg)
		if !r.IsError || strings.Contains(r.Flatten(), secret.Error()) {
			t.Fatal(r)
		}
	}
	b.saveErr = nil
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if r := callMemory(t, s, ctx, "RecordMemory", saveFact); !r.IsError || b.fact.Name != "" {
		t.Fatal(r, b)
	}
}

func TestMemoryBackendRejectsBeforeModel(t *testing.T) {
	dir := t.TempDir()
	failure := errors.New("unavailable")
	for name, cfg := range map[string]MemoryOptions{
		"nil backend":   {Backend: (*memory.Store)(nil)},
		"conflict":      {Store: memory.NewStore(dir), Backend: &testMemoryBackend{}},
		"missing index": {Backend: struct{ memory.Backend }{&testMemoryBackend{}}, IncludeIndexInPrompt: true},
		"index":         {Backend: &testMemoryBackend{indexErr: failure}, IncludeIndexInPrompt: true},
		"search":        {Backend: &testMemoryBackend{searchErr: failure}, AutoInject: true},
	} {
		t.Run(name, func(t *testing.T) {
			s := NewSession(Options{DisableBackgroundTasks: true, Tools: []tool.CoreTool{}, Memory: &cfg, NonStreaming: true,
				Deps: harness.QueryDeps{CallModelSync: func(context.Context, llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
					panic("unexpected model call")
				}}})
			defer s.Close()
			var got error
			for _, err := range s.Prompt(t.Context(), "deploy") {
				got = err
			}
			if got == nil || len(s.Messages()) != 0 {
				t.Fatal(got, s.Messages())
			}
			if name == "index" || name == "search" {
				if !errors.Is(got, failure) {
					t.Fatal(got)
				}
			} else if _, ok := s.registry.Get("RecordMemory"); ok {
				t.Fatal("configured ambiguous writer")
			}
		})
	}
	if files, err := os.ReadDir(dir); err != nil || len(files) != 0 {
		t.Fatal(files, err)
	}
}

func TestMemoryLegacyStoreBinding(t *testing.T) {
	store := memory.NewStore(t.TempDir())
	s := NewSession(Options{DisableBackgroundTasks: true, Tools: []tool.CoreTool{}, Memory: &MemoryOptions{Store: store, IncludeIndexInPrompt: true}})
	defer s.Close()
	if r := callMemory(t, s, t.Context(), "RecordMemory", saveFact); r.IsError {
		t.Fatal(r)
	}
	if m, err := store.Read("Deploy"); err != nil || strings.TrimSpace(m.Content) != "from agent" {
		t.Fatal(m, err)
	}
	if r := callMemory(t, s, t.Context(), "RecallMemory", `{"query":"deploy"}`); r.IsError || !strings.Contains(r.Flatten(), "from agent") {
		t.Fatal(r)
	}
	system, err := s.system(t.Context())
	if err != nil || len(system) != 1 || system[0] != store.SystemSegment() || !strings.Contains(system[0], "Deploy") {
		t.Fatal(system, err)
	}
}
