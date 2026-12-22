package llm_test

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/agentcore"
	"github.com/InfinRatio/norma-e/harness"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/tool"
)

const geminiOK = `{"candidates":[{"content":{"parts":[{"text":"answer"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":6,"cachedContentTokenCount":4,"toolUsePromptTokenCount":1,"thoughtsTokenCount":2,"candidatesTokenCount":1,"totalTokenCount":10}}`

func geminiSSE(data string) string { return "data: " + data + "\n\n" }

func TestGeminiPromptBlocks(t *testing.T) {
	for _, stream := range []bool{false, true} {
		m := newMeter(t, 20, 10)
		calls := 0
		p := metered(t, m, llm.FormatGemini, func(r *http.Request) (*http.Response, error) {
			calls++
			path := "/models/m:generateContent"
			if stream {
				path = "/models/m:streamGenerateContent?alt=sse"
			}
			if r.URL.RequestURI() != path || r.Header.Get("x-goog-api-key") != "fixture" || r.Method != "POST" {
				t.Fatal(r.URL)
			}
			raw, _ := io.ReadAll(r.Body)
			if !strings.Contains(string(raw), `"store":false`) {
				t.Fatal("missing explicit request logging opt-out")
			}
			rest := string(raw)
			for _, s := range []string{`"role":"user"`, `"text":"before"`, `"inlineData":{"mimeType":"image/png","data":"YWJj"}`, `"mimeType":"application/pdf"`, `"mimeType":"audio/wav"`, `"mimeType":"video/mp4"`, `"fileData":{"mimeType":"video/mp4","fileUri":"https://fixture.invalid/movie"}`, `"text":"after"`, `"maxOutputTokens":10`} {
				var ok bool
				_, rest, ok = strings.Cut(rest, s)
				if !ok {
					t.Fatalf("missing %s in %s", s, raw)
				}
			}
			if stream {
				return response(200, geminiSSE(`{"usageMetadata":{"promptTokenCount":6,"totalTokenCount":6}}`)+geminiSSE(geminiOK)), nil
			}
			return response(200, geminiOK), nil
		})
		sess := agentcore.NewSession(agentcore.Options{Provider: p, Tools: []tool.CoreTool{}, DisableBackgroundTasks: true, NonStreaming: !stream, MaxTokens: 10, Media: &agentcore.MediaOptions{Store: agentcore.FileMediaStore(t.TempDir())}})
		var answer string
		for ev, err := range sess.PromptBlocks(t.Context(), llm.TextBlock("before"), llm.ImageBlock("image/png", "YWJj"), llm.DocumentBlock("application/pdf", "YWJj"), llm.AudioBlock("audio/wav", "YWJj"), llm.VideoBlock("video/mp4", "YWJj"), llm.ContentBlock{Type: llm.BlockVideo, Source: &llm.BlockSource{Type: "file", MediaType: "video/mp4", FileID: "https://fixture.invalid/movie"}}, llm.TextBlock("after")) {
			if err != nil {
				t.Fatal(err)
			}
			if ev.Kind == harness.KindResult && ev.Terminal.CompletionError() != nil {
				t.Fatal(ev.Terminal.CompletionError())
			}
			if ev.Kind == harness.KindText {
				answer += ev.Text
			}
		}
		sess.Close()
		if answer != "answer" {
			t.Fatal(answer)
		}
		u := snapshot(t, m)
		if u.Confirmed != 1 || u.InputTokens != 7 || u.OutputTokens != 3 || u.CacheReadTokens != 4 || u.Reserved != 0 {
			t.Fatal(u)
		}
		if _, err := invoke(t.Context(), p, stream); !errors.Is(err, llm.ErrTokenBudget) || calls != 1 {
			t.Fatal(err, calls)
		}
	}
}

func TestGeminiToolReplay(t *testing.T) {
	const parts = `{"candidates":[{"content":{"parts":[{"text":"reason","thought":true},{"text":"one"},{"text":"two","thoughtSignature":"text-sig"},{"functionCall":{"name":"Read","args":{"path":"a"}},"thoughtSignature":"sig"},{"functionCall":{"id":"b","name":"Read","args":{}}}]},"finishReason":"STOP"}]}`
	for _, stream := range []bool{false, true} {
		calls := 0
		p := metered(t, nil, llm.FormatGemini, func(r *http.Request) (*http.Response, error) {
			raw, _ := io.ReadAll(r.Body)
			body := string(raw)
			calls++
			if !json.Valid(raw) || !strings.Contains(body, `"parametersJsonSchema":{"type":"object"}`) || !strings.Contains(body, `"systemInstruction":{"parts":[{"text":"sys"}]}`) {
				t.Fatal(body)
			}
			if calls == 1 {
				if stream {
					return response(200, geminiSSE(parts)), nil
				}
				return response(200, parts), nil
			}
			for _, want := range []string{`"role":"model"`, `"text":"two","thoughtSignature":"text-sig"`, `"thoughtSignature":"sig","functionCall":{"name":"Read","args":{"path":"a"}}`, `"functionResponse":{"name":"Read","response":{"output":"img"},"parts":[{"inlineData":{"mimeType":"image/png","data":"YWJj"}}]`, `"id":"b","name":"Read","response":{"error":"failed"}`} {
				if !strings.Contains(body, want) {
					t.Fatalf("%s missing in %s", want, body)
				}
			}
			if strings.Contains(body, "gemini_local_") || strings.Contains(body, "reason") {
				t.Fatal(body)
			}
			return response(200, geminiOK), nil
		})
		req := llm.CompletionRequest{Messages: []llm.Message{llm.UserText("go")}, System: []string{"sys"}, Tools: []llm.ToolSchema{{Name: "Read", InputSchema: map[string]any{"type": "object"}}}}
		var msg llm.Message
		var stop string
		if stream {
			a := llm.NewAccumulator()
			for ev, err := range p.Stream(t.Context(), req) {
				if err != nil {
					t.Fatal(err)
				}
				a.Add(ev)
			}
			msg, stop = a.Message(), a.StopReason
		} else {
			var err error
			msg, stop, _, err = p.Complete(t.Context(), req)
			if err != nil {
				t.Fatal(err)
			}
		}
		uses := msg.ToolUses()
		if stop != "tool_use" || len(uses) != 2 || uses[0].ID == "" || uses[1].ID != "b" || msg.Content[0].Thinking != "reason" {
			t.Fatal(stop, msg)
		}
		result := llm.ToolResultText(uses[0].ID, "img", false)
		result.Content = append(result.Content, llm.ImageBlock("image/png", "YWJj"))
		req.Messages = append(req.Messages, msg, llm.Message{Role: llm.RoleUser, Content: []llm.ContentBlock{result, llm.ToolResultText("b", "failed", true)}})
		if _, _, _, err := p.Complete(t.Context(), req); err != nil {
			t.Fatal(err)
		}
	}
}

func TestGeminiFailClosed(t *testing.T) {
	for _, raw := range []string{
		`{"candidates":[{"content":{"parts":[{"text":"partial"}]}}],"usageMetadata":{"promptTokenCount":2,"totalTokenCount":2}}`,
		`{"promptFeedback":{"blockReason":"SAFETY"}}`,
		`{"candidates":[{"finishReason":"MALFORMED_FUNCTION_CALL"}]}`,
		`{"candidates":[{"finishReason":"MAX_TOKENS","content":{"parts":[{"functionCall":{"name":"Read"}}]}}]}`,
		`{"error":{"message":"bad request"}}`,
	} {
		m := newMeter(t, 20, 10)
		p := metered(t, m, llm.FormatGemini, func(*http.Request) (*http.Response, error) { return response(200, geminiSSE(raw)), nil })
		if _, err := invoke(t.Context(), p, true); err == nil || snapshot(t, m).Reserved != 20 {
			t.Fatal(raw, err)
		}
	}
	m := newMeter(t, 20, 10)
	rt := memoryTransport(func(*http.Request) (*http.Response, error) { t.Fatal("unexpected transport"); return nil, nil })
	p, err := llm.NewProvider(llm.Config{Format: llm.FormatGemini, Model: "m", APIKey: "fixture", Meter: m, Media: &llm.MediaPolicy{MaxAudioSeconds: 2}, HTTPClient: &http.Client{Transport: rt}})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		b    llm.ContentBlock
		want error
	}{
		{llm.AudioBlock("audio/wav", "YWJj"), llm.ErrMediaBudget},
		{llm.VideoBlock("audio/wav", "YWJj"), llm.ErrUnsupportedMedia},
		{llm.ImageBlock("image/png", "bad!"), llm.ErrUnsupportedMedia},
		{llm.ContentBlock{Type: llm.BlockVideo, Source: &llm.BlockSource{Type: "file", MediaType: "video/mp4", FileID: "foreign-id"}}, llm.ErrUnsupportedMedia},
	} {
		_, _, _, err := p.Complete(t.Context(), llm.CompletionRequest{MaxTokens: 10, Messages: []llm.Message{{Role: llm.RoleUser, Content: []llm.ContentBlock{tc.b}}}})
		if !errors.Is(err, tc.want) || snapshot(t, m).Attempts != 0 {
			t.Fatal(err)
		}
	}
}

func TestGeminiInterimUsageDoesNotReleaseReservation(t *testing.T) {
	m := newMeter(t, 20, 10)
	p := metered(t, m, llm.FormatGemini, func(*http.Request) (*http.Response, error) {
		return response(200, geminiSSE(`{"usageMetadata":{"promptTokenCount":2,"totalTokenCount":2}}`)+geminiSSE(`{"candidates":[{"content":{"parts":[{"text":"done"}]},"finishReason":"STOP"}]}`)), nil
	})
	if _, err := invoke(t.Context(), p, true); err != nil || snapshot(t, m).Reserved != 20 {
		t.Fatal(err, snapshot(t, m))
	}
}
