package agentcore

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/memory"
	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/tool"
	"github.com/InfinRatio/norma-e/transcript"
)

func TestPromptBlocksMediaResume(t *testing.T) {
	store := memory.NewStore(t.TempDir())
	if err := store.Save(memory.Memory{Name: "project", Type: memory.TypeProject, Content: "UNIQUE_FACT_123"}); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	calls := 0
	id := digest([]byte("abc"))
	opts := Options{DisableBackgroundTasks: true, Tools: []tool.CoreTool{}, Transcript: transcript.NewStore(t.TempDir()), Memory: &MemoryOptions{Store: store, AutoInject: true, Deduplicate: true}, NonStreaming: true,
		Media:          &MediaOptions{Store: FileMediaStore(dir), EnableRecall: true, KeepRecent: 1, Deduplicate: true, MaxRecallBytes: 3},
		PermissionMode: permission.ModeBypass,
		Deps: harness.QueryDeps{CallModelSync: func(_ context.Context, r llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
			calls++
			count := 0
			for _, m := range r.Messages {
				count += strings.Count(m.Text(), "UNIQUE_FACT_123")
			}
			if count != 1 {
				t.Fatalf("facts %d", count)
			}
			last := r.Messages[len(r.Messages)-1].Content
			switch calls {
			case 1:
				if last[0].Text != "project" || last[1].Source.Data != "YWJj" || last[2].Text != "after" || last[3].Source.Data != "YWJj" {
					t.Fatal(last)
				}
			case 2:
				var found bool
				for _, m := range r.Messages {
					if strings.Contains(m.Text(), id) {
						found = true
					}
				}
				if !found {
					t.Fatal("missing reference")
				}
				return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockToolUse, Name: "RecallMedia", ID: "r", Input: []byte(`{"id":"` + id + `"}`)}}}, "tool_use", llm.Usage{}, nil
			case 3:
				if last[0].IsError || last[0].ToolUseID != "r" || last[0].Content[0].Source.Data != "YWJj" {
					t.Fatal(last)
				}
			}
			return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("done")}}, "end_turn", llm.Usage{}, nil
		}}}
	s := NewSession(opts)
	img := llm.ImageBlock("image/png", "YWJj")
	prompt := s.PromptBlocks(t.Context(), llm.TextBlock("project"), img, llm.TextBlock("after"), img)
	img.Source.Data = "changed"
	for _, err := range prompt {
		if err != nil {
			t.Fatal(err)
		}
	}
	sid := s.SessionID()
	s.Close()
	files, err := os.ReadDir(dir)
	if err != nil || len(files) != 1 {
		t.Fatal(files, err)
	}
	resumed := NewSession(opts)
	defer resumed.Close()
	if err := resumed.Resume(sid); err != nil {
		t.Fatal(err)
	}
	drainPrompt(t, resumed, "project")
	if calls != 3 {
		t.Fatal(calls)
	}
	raw, err := os.ReadFile(opts.Transcript.MainPath(sid))
	if err != nil || strings.Contains(string(raw), "YWJj") || !strings.Contains(string(raw), id) {
		t.Fatal("incorrect transcript", err)
	}
	recall, _ := resumed.registry.Get("RecallMedia")
	arg := json.RawMessage(`{"id":"` + id + `"}`)
	if err := os.WriteFile(filepath.Join(dir, id), []byte("bad"), 0600); err != nil {
		t.Fatal(err)
	}
	if res, _ := recall.Call(t.Context(), arg, nil); !res.IsError {
		t.Fatal("corrupt attachment accepted")
	}
	resumed.Reset()
	if len(resumed.media.known) > 0 {
		t.Fatal("index survived reset")
	}
	if res, _ := recall.Call(t.Context(), arg, nil); !res.IsError {
		t.Fatal("cross-session recall")
	}
}

func TestMediaClipAndProjection(t *testing.T) {
	m := &sessionMedia{MediaOptions: MediaOptions{Store: FileMediaStore(t.TempDir()), KeepRecent: 1, Preview: func(context.Context, llm.ContentBlock) ([]llm.ContentBlock, error) {
		return []llm.ContentBlock{llm.TextBlock("old recording")}, nil
	},
		Clip: func(_ context.Context, b llm.ContentBlock, start, end float64) (llm.ContentBlock, error) {
			if b.Source.Data != "YWJj" || start != 1 || end != 2 {
				t.Fatal("bad clip input")
			}
			return llm.AudioBlock("audio/wav", "YQ=="), nil
		}, MaxRecallBytes: 1}}
	m.reset(nil)
	msg, err := m.Archive(t.Context(), llm.Message{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.AudioBlock("audio/wav", "YWJj")}})
	if err != nil {
		t.Fatal(err)
	}
	view, err := m.View(t.Context(), []llm.Message{msg, llm.UserText("next")})
	if err != nil || !strings.Contains(view[0].Text(), "old recording") || msg.Content[0].Source.Data != "" {
		t.Fatal(view, err)
	}
	recall := m.recallTool()
	for _, tc := range []struct {
		args string
		fail bool
	}{{"", true}, {`,"start_seconds":2,"end_seconds":1`, true}, {`,"start_seconds":1,"end_seconds":2`, false}} {
		res, err := recall.Call(t.Context(), json.RawMessage(`{"id":"`+msg.Content[0].Source.FileID+`"`+tc.args+"}"), nil)
		if err != nil || res.IsError != tc.fail {
			t.Fatal(res, err)
		}
	}
}

func TestPromptBlocksInvalid(t *testing.T) {
	s := NewSession(Options{DisableBackgroundTasks: true})
	defer s.Close()
	for _, b := range []llm.ContentBlock{{Type: llm.BlockToolUse}, {Type: llm.BlockImage, Source: &llm.BlockSource{Type: "stored"}}} {
		var failed bool
		for _, err := range s.PromptBlocks(t.Context(), b) {
			failed = err != nil
		}
		if !failed || len(s.Messages()) != 0 {
			t.Fatal("bad prompt committed")
		}
	}
}

func TestMediaScreenshotHistory(t *testing.T) {
	// Cycle through three actual PNGs for 100 turns without a network provider.
	var images []llm.ContentBlock
	for i := 1; i <= 3; i++ {
		frame := image.NewRGBA(image.Rect(0, 0, 8, 8))
		frame.Set(0, 0, color.RGBA{R: uint8(i), A: 255})
		var buf bytes.Buffer
		if err := png.Encode(&buf, frame); err != nil {
			t.Fatal(err)
		}
		images = append(images, llm.ImageBlock(llm.MediaTypePNG, base64.StdEncoding.EncodeToString(buf.Bytes())))
	}
	calls, peak := 0, 0
	dir := t.TempDir()
	opts := Options{
		DisableBackgroundTasks: true, Tools: []tool.CoreTool{}, NonStreaming: true,
		Media: &MediaOptions{Store: FileMediaStore(dir), KeepRecent: 10, Deduplicate: true},
	}
	opts.Deps.CallModelSync = func(_ context.Context, r llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
		seen := map[string]bool{}
		for _, msg := range r.Messages {
			for _, b := range msg.Content {
				if !b.IsMedia() {
					continue
				}
				if b.Source.Type != "base64" || seen[b.Source.Data] {
					t.Fatal("unresolved or repeated frame", calls)
				}
				seen[b.Source.Data] = true
			}
		}
		if !seen[images[calls%3].Source.Data] {
			t.Fatal("latest image missing", calls)
		}
		peak = max(peak, len(seen))
		calls++
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("ok")}}, "end_turn", llm.Usage{}, nil
	}
	s := NewSession(opts)
	defer s.Close()
	for i := 0; i < 100; i++ {
		for ev, err := range s.PromptBlocks(t.Context(), images[i%3]) {
			if err != nil {
				t.Fatal(err)
			}
			if ev.Terminal != nil && ev.Terminal.CompletionError() != nil {
				t.Fatal(ev.Terminal.CompletionError())
			}
		}
	}
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 3 || calls != 100 || peak != 3 || len(s.Messages()) != 200 {
		t.Fatalf("files=%d calls=%d peak=%d history=%d err=%v", len(entries), calls, peak, len(s.Messages()), err)
	}
	for i, m := range s.Messages() {
		if i%2 == 0 && (m.Content[0].Source.Type != "stored" || m.Content[0].Source.Data != "") {
			t.Fatal("inline bytes retained")
		}
	}
}
