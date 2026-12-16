package noaadapter

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/noa"
	"github.com/InfinRatio/norma-e/transcript"
)

// Local transcripts are private and deliberately outside version control.
// Read them without opening a writer or running any of the archived programs.
func TestOfflineCompressionSnapshots(t *testing.T) {
	root := filepath.Join("..", "docs", "sdk-samples-2026-12-16", "_raw")
	if _, err := os.Stat(root); os.IsNotExist(err) {
		t.Skip("local SDK samples unavailable")
	}
	dirs, err := filepath.Glob(filepath.Join(root, "*", "*-noa"))
	if err != nil || len(dirs) < 18 {
		t.Fatalf("incomplete sample set: %d directories, %v", len(dirs), err)
	}
	marshal := func(t *testing.T, ms []llm.Message) string {
		t.Helper()
		b, err := json.Marshal(ms)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	for _, dir := range dirs {
		name := filepath.Base(filepath.Dir(dir)) + "/" + filepath.Base(dir)
		t.Run(name, func(t *testing.T) {
			files, err := filepath.Glob(filepath.Join(dir, "transcripts", "*.jsonl"))
			if err != nil || len(files) != 1 {
				t.Fatalf("transcript: %v %v", files, err)
			}
			id := strings.TrimSuffix(filepath.Base(files[0]), ".jsonl")
			records, err := transcript.NewStore(filepath.Dir(files[0])).Load(files[0])
			if err != nil {
				t.Fatal(err)
			}
			msgs, _ := transcript.Messages(records)
			path := filepath.Join(dir, id)
			st, err := NewStateStore(path).Load(id, path)
			if err != nil || len(st.Blocks) == 0 {
				t.Fatalf("state: %v", err)
			}
			check := func(ms []llm.Message, state noa.CompressionState) int {
				before := marshal(t, ms)
				cores, side := Project(ms)
				res := noa.ProcessTurn(noa.ProcessTurnInput{Messages: cores, Config: noa.DefaultConfig(65536), State: state})
				view := Reassemble(res.Messages, ms, side, ReassembleOptions{State: &res.State, Tag: true})
				dots, solo, think := 0, 0, 0
				for _, m := range view {
					if m.Role == llm.RoleAssistant && m.Text() == "…" {
						dots++
					}
					if m.Role == llm.RoleAssistant && m.Text() == "" && len(m.ToolUses()) == 0 {
						solo++
					}
					for _, b := range m.Content {
						think += len(b.Thinking)
					}
				}
				if before != marshal(t, ms) {
					t.Fatal("history changed")
				}
				raw := marshal(t, view)
				size := len(raw)
				if want, ok := map[string]int{"offline/0-openai-noa": 4, "offline/1-openai-noa": 1}[name]; ok && dots != want {
					t.Errorf("original ellipses: got %d want %d", dots, want)
				}
				t.Logf("blocks=%d view bytes=%d reasoning bytes=%d reasoning-only=%d", len(state.Blocks), size, think, solo)
				if solo != 0 {
					t.Errorf("%d orphaned reasoning messages", solo)
				}
				if !strings.Contains(raw, "永久编号") {
					t.Error("original task lost")
				}
				return size
			}
			check(msgs, st)
			if name == "last/1-openai-noa" || name == "last/1-anthropic-noa" {
				replayFailedCompressions(t, msgs)
			}
			if name != "recovery/1-openai-noa" {
				return
			}
			// Round 61: replay the same history at the three archived block boundaries.
			if len(st.Blocks) < 12 || len(msgs) < 215 {
				t.Fatal("missing checkpoints")
			}
			prior := 0
			for i, n := range []int{10, 11, 12} {
				state := noa.CloneState(st)
				state.Blocks = state.Blocks[:n]
				consumed := map[string]bool{}
				for _, b := range state.Blocks {
					for _, child := range b.DirectBlockIDs {
						consumed[child] = true
					}
				}
				for j, b := range state.Blocks {
					state.Blocks[j].Active = !consumed[b.BlockID]
				}
				limit := []int{211, 213, 215}[i]
				if uses := msgs[limit-2].ToolUses(); i > 0 && (len(uses) != 1 || uses[0].ID != state.Blocks[n-1].CompressCallID) {
					t.Fatal("unexpected checkpoint")
				}
				size := check(msgs[:limit], state)
				if i > 0 && size >= prior {
					t.Errorf("view did not shrink: %d to %d bytes", prior, size)
				}
				prior = size
			}
		})
	}
}

// Feed archived call/result pairs to a fresh session. Never execute the
// archived calls or open the original archive for writing.
func replayFailedCompressions(t *testing.T, msgs []llm.Message) {
	t.Helper()
	s := edgeSession(t)
	var pairs []llm.Message
	for i := 1; i < len(msgs); i++ {
		calls := msgs[i-1].ToolUses()
		parts := msgs[i].Content
		if len(calls) != 1 || calls[0].Name != noa.CompressToolName || len(parts) != 1 || parts[0].Type != llm.BlockToolResult || parts[0].ToolUseID != calls[0].ID || !strings.Contains(flattenToolResult(parts[0].Content), "This exact range set has already failed") {
			pairs = nil
			continue
		}
		pairs = append(pairs, msgs[i-1], msgs[i])
		if len(pairs) == 2*s.Config().MaxCompressAttempts {
			break
		}
		i++
	}
	if len(pairs) != 2*s.Config().MaxCompressAttempts {
		t.Fatal("missing failed compression sequence")
	}
	history := []llm.Message{userText("continue")}
	s.View(history)
	for i := 0; i < len(pairs); i += 2 {
		history = append(history, pairs[i:i+2]...)
		s.View(history)
		s.View(history)
		if s.stalled != 1+i/2 || s.compressionPaused() != (i+2 == len(pairs)) {
			t.Fatalf("unexpected pause state after %d attempts", 1+i/2)
		}
	}
	history = append(history, assistantWith(toolUse("other", "Read", "{}")), toolResult("other", "ok"))
	s.View(history)
	if s.compressionPaused() {
		t.Fatal("other work did not restore compression")
	}
}
