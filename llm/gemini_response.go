package llm

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"strings"
)

type geminiFrame struct {
	Candidates []struct {
		Content geminiContent `json:"content"`
		Finish  string        `json:"finishReason"`
	} `json:"candidates"`
	Usage    *geminiUsage `json:"usageMetadata"`
	Feedback struct {
		Block string `json:"blockReason"`
	} `json:"promptFeedback"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

type geminiUsage struct {
	Prompt     int `json:"promptTokenCount"`
	Cached     int `json:"cachedContentTokenCount"`
	Tool       int `json:"toolUsePromptTokenCount"`
	Thoughts   int `json:"thoughtsTokenCount"`
	Candidates int `json:"candidatesTokenCount"`
	Total      int `json:"totalTokenCount"`
}

// Prompt already includes cache reads. Total also includes thoughts and
// tool-use prompts. A missing or contradictory total cannot release a hold.
func (g *geminiUsage) normalize() (Usage, bool) {
	if g == nil || g.Prompt <= 0 || g.Tool < 0 || g.Cached < 0 || g.Cached > g.Prompt || g.Thoughts < 0 || g.Candidates < 0 {
		return Usage{}, false
	}
	u := Usage{InputTokens: g.Prompt + g.Tool, CacheReadTokens: g.Cached, OutputTokens: g.Candidates + g.Thoughts}
	if g.Prompt > g.Total || g.Tool > g.Total-g.Prompt || g.Candidates > g.Total-u.InputTokens || g.Thoughts > g.Total-u.InputTokens-g.Candidates {
		return u, false
	}
	u.OutputTokens = g.Total - u.InputTokens
	return u, true
}

type geminiDecoder struct {
	finish string
	calls  int
	usage  *geminiUsage
	ids    map[string]bool
}

func (d *geminiDecoder) decode(raw []byte) ([]StreamEvent, error) {
	var f geminiFrame
	if err := json.Unmarshal(raw, &f); err != nil {
		return nil, fmt.Errorf("gemini: decode response: %w", err)
	}
	if f.Error != nil {
		return nil, fmt.Errorf("gemini: %s", f.Error.Message)
	}
	if f.Feedback.Block != "" {
		return nil, fmt.Errorf("gemini: blocked prompt (%s)", f.Feedback.Block)
	}
	// An interim usage snapshot cannot settle a later unmetered finish.
	if f.Usage != nil || len(f.Candidates) > 0 {
		d.usage = f.Usage
	}
	if len(f.Candidates) == 0 {
		return nil, nil
	}
	if len(f.Candidates) != 1 {
		return nil, fmt.Errorf("gemini: expected one candidate")
	}
	c := f.Candidates[0]
	if c.Finish != "" {
		d.finish = c.Finish
	}
	var events []StreamEvent
	for _, part := range c.Content.Parts {
		switch {
		case part.Call != nil:
			call := part.Call
			if call.Name == "" || call.WillContinue || len(call.Partial) > 0 {
				return nil, fmt.Errorf("gemini: incomplete function call")
			}
			args := strings.TrimSpace(string(call.Args))
			if args == "" {
				args = "{}"
			}
			if !strings.HasPrefix(args, "{") {
				return nil, fmt.Errorf("gemini: expected object arguments")
			}
			if call.ID == "" {
				call.ID = geminiLocalID + rand.Text()
			}
			if d.ids == nil {
				d.ids = map[string]bool{}
			}
			if d.ids[call.ID] {
				return nil, fmt.Errorf("gemini: duplicate function call id")
			}
			d.ids[call.ID] = true
			events = append(events, StreamEvent{Type: SEToolUseStart, ToolName: call.Name, ToolID: call.ID, ToolIndex: d.calls, HasToolIndex: true},
				StreamEvent{Type: SEToolInputJSON, Text: args, ToolIndex: d.calls, HasToolIndex: true})
			if part.Signature != "" {
				events = append(events, StreamEvent{Type: SEToolUseSignature, Text: part.Signature, ToolIndex: d.calls, HasToolIndex: true})
			}
			d.calls++
		case part.Inline != nil || part.File != nil:
			return nil, fmt.Errorf("gemini: media output is unsupported")
		case part.Text != nil || part.Signature != "":
			ev := StreamEvent{Type: SETextDelta, PartSignature: part.Signature}
			if part.Thought {
				ev.Type = SEThinkingDelta
			}
			if part.Text != nil {
				ev.Text = *part.Text
			}
			events = append(events, ev)
		default:
			return nil, fmt.Errorf("gemini: unsupported response part")
		}
	}
	return events, nil
}

func (d *geminiDecoder) terminal(charge *TokenAttempt) (StreamEvent, error) {
	if d.finish == "" {
		return StreamEvent{}, fmt.Errorf("gemini: %w", io.ErrUnexpectedEOF)
	}
	u, complete := d.usage.normalize()
	if complete {
		if err := charge.Confirm(u); err != nil {
			return StreamEvent{}, err
		}
	}
	ev := StreamEvent{Type: SEMessageDelta, StopReason: "end_turn", Usage: u}
	switch d.finish {
	case "STOP":
		if d.calls > 0 {
			ev.StopReason = "tool_use"
		}
	case "MAX_TOKENS":
		if d.calls > 0 {
			return StreamEvent{}, fmt.Errorf("gemini: truncated tool turn")
		}
		ev.StopReason = "max_tokens"
	default:
		return StreamEvent{}, fmt.Errorf("gemini: generation stopped (%s)", d.finish)
	}
	return ev, nil
}

// Stream and Complete share the part decoder and accounting. Complete still
// uses a single ordinary JSON request, without the SSE endpoint.
func (p *geminiProvider) events(ctx context.Context, req CompletionRequest, stream bool) iter.Seq2[StreamEvent, error] {
	return func(yield func(StreamEvent, error) bool) {
		resp, err := p.send(ctx, req, stream)
		if err != nil {
			yield(StreamEvent{}, err)
			return
		}
		defer resp.Body.Close()
		if !yield(StreamEvent{Type: SEMessageStart}, nil) {
			return
		}
		var d geminiDecoder
		scan := newSSEScanner(resp.Body)
		for {
			var raw []byte
			if stream {
				var data string
				_, data, err = scan.next()
				if err == io.EOF {
					break
				}
				if err == nil && data == "" {
					continue
				}
				raw = []byte(data)
			} else {
				raw, err = io.ReadAll(resp.Body)
			}
			if err != nil {
				yield(StreamEvent{}, err)
				return
			}
			events, err := d.decode(raw)
			if err != nil {
				yield(StreamEvent{}, err)
				return
			}
			for _, ev := range events {
				if !yield(ev, nil) {
					return
				}
			}
			if !stream {
				break
			}
		}
		ev, err := d.terminal(resp.charge)
		if yield(ev, err) && err == nil {
			yield(StreamEvent{Type: SEMessageStop}, nil)
		}
	}
}

func (p *geminiProvider) Stream(ctx context.Context, req CompletionRequest) iter.Seq2[StreamEvent, error] {
	return p.events(ctx, req, true)
}

func (p *geminiProvider) Complete(ctx context.Context, req CompletionRequest) (Message, string, Usage, error) {
	acc := NewAccumulator()
	for ev, err := range p.events(ctx, req, false) {
		if err != nil {
			return Message{}, "", Usage{}, err
		}
		acc.Add(ev)
	}
	return acc.Message(), acc.StopReason, acc.Usage, nil
}
