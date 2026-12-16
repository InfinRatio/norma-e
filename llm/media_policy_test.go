package llm_test

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/InfinRatio/norma-e/llm"
)

func TestMediaWireAndBudget(t *testing.T) {
	for _, stream := range []bool{false, true} {
		audio := llm.AudioBlock("audio/wav", "YWJj")
		video := llm.VideoBlock("video/mp4", "ZGVm")
		req := llm.CompletionRequest{MaxTokens: 10, Messages: []llm.Message{
			{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.TextBlock("first"), audio, llm.TextBlock("second"), video}},
		}}
		calls := 0
		meter := newMeter(t, 29, 10)
		policy := llm.MediaPolicy{ChatInputAudio: true, ChatVideoURL: true, MaxMediaTokens: 6, MaxAudioSeconds: 2, MaxVideoFrames: 5, Measure: func(b llm.ContentBlock) llm.MediaCost {
			return llm.MediaCost{Tokens: 3, AudioSeconds: 2, VideoFrames: 5}
		}}
		rt := memoryTransport(func(r *http.Request) (*http.Response, error) {
			calls++
			raw, _ := io.ReadAll(r.Body)
			wire := string(raw)
			for _, s := range []string{"first", `"input_audio":{"data":"YWJj","format":"wav"}`, "second", `"video_url":{"url":"data:video/mp4;base64,ZGVm"}`} {
				_, rest, ok := strings.Cut(wire, s)
				if !ok {
					t.Fatalf("missing %s in %s", s, wire)
				}
				wire = rest
			}
			if stream {
				return response(200, chatSSE), nil
			}
			return response(200, chatOK), nil
		})
		run := func(f llm.Format, pol *llm.MediaPolicy) error {
			p, err := llm.NewProvider(llm.Config{Format: f, APIKey: "fixture", Model: "m", HTTPClient: &http.Client{Transport: rt}, Meter: meter, Media: pol})
			if err != nil {
				t.Fatal(err)
			}
			if stream {
				for _, err := range p.Stream(t.Context(), req) {
					if err != nil {
						return err
					}
				}
				return nil
			}
			_, _, _, err = p.Complete(t.Context(), req)
			return err
		}
		for _, f := range []llm.Format{llm.FormatAnthropic, llm.FormatOpenAI, llm.FormatOpenAIResponses} {
			if err := run(f, nil); !errors.Is(err, llm.ErrUnsupportedMedia) {
				t.Fatal(f, err)
			}
		}
		for _, change := range []func(*llm.MediaPolicy){
			func(p *llm.MediaPolicy) { p.MaxRequestBytes = 1 }, func(p *llm.MediaPolicy) { p.MaxAudioSeconds = 1 },
			func(p *llm.MediaPolicy) { p.MaxVideoFrames = 4 }, func(p *llm.MediaPolicy) { p.Measure = nil },
			func(p *llm.MediaPolicy) { p.MaxMediaTokens = 5 },
		} {
			pol := policy
			change(&pol)
			if err := run(llm.FormatOpenAI, &pol); !errors.Is(err, llm.ErrMediaBudget) {
				t.Fatal(err)
			}
		}
		if calls != 0 || snapshot(t, meter).Attempts != 0 {
			t.Fatal("preflight sent a request")
		}
		for i := 0; i < 2; i++ {
			if err := run(llm.FormatOpenAI, &policy); err != nil {
				t.Fatal(err)
			}
		}
		if err := run(llm.FormatOpenAI, &policy); !errors.Is(err, llm.ErrTokenBudget) || calls != 2 {
			t.Fatal(err, calls)
		}
	}
}

func TestMediaFallbackNested(t *testing.T) {
	for _, f := range []llm.Format{llm.FormatAnthropic, llm.FormatOpenAI, llm.FormatOpenAIResponses} {
		calls := 0
		rt := memoryTransport(func(r *http.Request) (*http.Response, error) {
			calls++
			raw, _ := io.ReadAll(r.Body)
			s := string(raw)
			if !strings.Contains(s, "[converted video attachment]") || !strings.Contains(s, "cG5n") || strings.Contains(s, "dmlk") {
				t.Fatalf("bad fallback: %s", s)
			}
			switch f {
			case llm.FormatOpenAI:
				return response(200, chatOK), nil
			case llm.FormatAnthropic:
				return response(200, `{"stop_reason":"end_turn","content":[{"type":"text","text":"ok"}]}`), nil
			}
			return response(200, `{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}`), nil
		})
		image := llm.ImageBlock("image/png", "cG5n")
		pol := &llm.MediaPolicy{MaxImages: 1, Resolve: func(_ context.Context, b llm.ContentBlock) ([]llm.ContentBlock, error) {
			return []llm.ContentBlock{image}, nil
		}}
		p, _ := llm.NewProvider(llm.Config{Format: f, Model: "m", APIKey: "fixture", Media: pol, HTTPClient: &http.Client{Transport: rt}})
		result := llm.ToolResultText("1", "ok", false)
		result.Content = append(result.Content, llm.VideoBlock("video/mp4", "dmlk"))
		req := llm.CompletionRequest{Messages: []llm.Message{{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{Type: llm.BlockToolUse, Name: "test", ID: "1", Input: []byte("{}")}}}, {Role: llm.RoleUser, Content: []llm.ContentBlock{result}}}}
		if _, _, _, err := p.Complete(t.Context(), req); err != nil {
			t.Fatal(f, err)
		}
		req.Messages[1].Content = append(req.Messages[1].Content, image)
		if _, _, _, err := p.Complete(t.Context(), req); !errors.Is(err, llm.ErrMediaBudget) || calls != 1 || result.Content[1].Type != llm.BlockVideo {
			t.Fatal(f, err, calls)
		}
	}
}
