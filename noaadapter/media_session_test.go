package noaadapter

import (
	"context"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/agentcore"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/permission"
)

func TestNOAMediaRecallPermission(t *testing.T) {
	for _, deny := range []bool{false, true} {
		opts := baseOptions()
		opts.DisableBackgroundTasks = true
		opts.Compaction = nil
		opts.NonStreaming = true
		opts.PermissionMode = permission.ModeBypass
		if deny {
			opts.DisallowedTools = []string{"RecallMedia"}
		}
		opts.Media = &agentcore.MediaOptions{Store: agentcore.FileMediaStore(t.TempDir()), KeepRecent: 1, EnableRecall: true}
		if err := Enable(&opts, Options{SessionID: "test", ArchiveBaseDir: t.TempDir()}); err != nil {
			t.Fatal(err)
		}
		var id string
		calls := 0
		opts.Deps.CallModelSync = func(_ context.Context, r llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
			calls++
			var seen, hasID, denied bool
			for _, m := range r.Messages {
				for _, b := range m.Content {
					if b.Type == llm.BlockToolResult && b.ToolUseID == "r" {
						denied = b.IsError
					}
					if b.Type == llm.BlockVideo && b.Source.Data == "YWJj" {
						seen = true
					}
					if id != "" && strings.Contains(b.Text, id) {
						hasID = true
					}
				}
			}
			switch calls {
			case 1:
				if !seen {
					t.Fatal("missing video")
				}
			case 2:
				if seen || !hasID {
					t.Fatal("missing reference", r.Messages)
				}
				return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockToolUse, Name: "RecallMedia", ID: "r", Input: []byte(`{"id":"` + id + `"}`)}}}, "tool_use", llm.Usage{}, nil
			case 3:
				if seen == deny || denied != deny {
					t.Fatal("recall permission", deny, r.Messages)
				}
			}
			return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("done")}}, "end_turn", llm.Usage{}, nil
		}
		s := agentcore.NewSession(opts)
		for _, err := range s.PromptBlocks(t.Context(), llm.TextBlock("inspect"), llm.VideoBlock("video/mp4", "YWJj")) {
			if err != nil {
				t.Fatal(err)
			}
		}
		id = s.Messages()[0].Content[1].Source.FileID
		for _, err := range s.Prompt(t.Context(), "recall") {
			if err != nil {
				t.Fatal(err)
			}
		}
		if calls != 3 {
			t.Fatal(calls)
		}
		s.Close()
	}
}
