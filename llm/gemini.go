package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
)

// Gemini Developer API, GenerateContent protocol. The configured model string
// remains the ledger key even if a caller includes the optional models/ prefix.
type geminiProvider struct {
	cfg   Config
	model string
}

type geminiPart struct {
	Text      *string       `json:"text,omitempty"`
	Thought   bool          `json:"thought,omitempty"`
	Signature string        `json:"thoughtSignature,omitempty"`
	Inline    *geminiBlob   `json:"inlineData,omitempty"`
	File      *geminiBlob   `json:"fileData,omitempty"`
	Call      *geminiCall   `json:"functionCall,omitempty"`
	Result    *geminiResult `json:"functionResponse,omitempty"`
}

type geminiBlob struct {
	MIME string `json:"mimeType"`
	Data string `json:"data,omitempty"`
	URI  string `json:"fileUri,omitempty"`
}

type geminiCall struct {
	ID           string          `json:"id,omitempty"`
	Name         string          `json:"name"`
	Args         json.RawMessage `json:"args,omitempty"`
	Partial      json.RawMessage `json:"partialArgs,omitempty"`
	WillContinue bool            `json:"willContinue,omitempty"`
}

type geminiResult struct {
	ID       string            `json:"id,omitempty"`
	Name     string            `json:"name"`
	Response map[string]string `json:"response"`
	Parts    []geminiPart      `json:"parts,omitempty"`
}

type geminiContent struct {
	Role  string       `json:"role,omitempty"`
	Parts []geminiPart `json:"parts"`
}

func geminiSupports(b ContentBlock) bool {
	s := b.Source
	switch b.Type {
	case BlockDocument:
		if s.MediaType != MediaTypePDF {
			return false
		}
	case BlockAudio, BlockImage, BlockVideo:
		prefix := string(b.Type) + "/"
		if !strings.HasPrefix(s.MediaType, prefix) || len(s.MediaType) == len(prefix) {
			return false
		}
	default:
		return false
	}
	if s.Type == "base64" {
		return s.Data != ""
	}
	u, err := url.Parse(geminiURI(s))
	return err == nil && u.Host != "" && u.User == nil && (u.Scheme == "https" || u.Scheme == "gs")
}

func geminiURI(s *BlockSource) string {
	switch s.Type {
	case "file":
		return s.FileID
	case "url":
		return s.URL
	}
	return ""
}

func geminiMedia(s *BlockSource) geminiPart {
	if s.Type == "base64" {
		return geminiPart{Inline: &geminiBlob{MIME: s.MediaType, Data: s.Data}}
	}
	return geminiPart{File: &geminiBlob{MIME: s.MediaType, URI: geminiURI(s)}}
}

// A local ID pairs calls with SDK results when Gemini omits the optional id.
const geminiLocalID = "gemini_local_"

func geminiContents(msgs []Message) ([]geminiContent, error) {
	var out []geminiContent
	calls := map[string]geminiCall{}
	for _, m := range mergeAdjacentSameRole(msgs) {
		c := geminiContent{Role: "user"}
		if m.Role == RoleAssistant {
			c.Role = "model"
		}
		for _, b := range m.Content {
			var part geminiPart
			switch b.Type {
			case BlockText:
				if b.Text == "" && b.ThoughtSignature == "" {
					continue
				}
				part.Text = &b.Text
			case BlockThinking:
				if b.ThoughtSignature == "" {
					continue
				}
				part.Thought = true
				part.Text = &b.Thinking
			case BlockToolUse:
				call := geminiCall{Name: b.Name, Args: b.Input, ID: b.ID}
				if strings.HasPrefix(call.ID, geminiLocalID) {
					call.ID = ""
				}
				calls[b.ID] = call
				part.Call = &call
			case BlockToolResult:
				call, ok := calls[b.ToolUseID]
				if !ok {
					return nil, fmt.Errorf("gemini: unmatched tool result %q", b.ToolUseID)
				}
				delete(calls, b.ToolUseID)
				key := "output"
				if b.IsError {
					key = "error"
				}
				result := &geminiResult{Name: call.Name, ID: call.ID, Response: map[string]string{key: flattenText(b.Content)}}
				for _, nested := range b.Content {
					if nested.IsMedia() {
						result.Parts = append(result.Parts, geminiMedia(nested.Source))
					}
				}
				part.Result = result
			default:
				if !b.IsMedia() {
					continue
				}
				part = geminiMedia(b.Source)
			}
			if m.Role == RoleAssistant {
				part.Signature = b.ThoughtSignature
			}
			c.Parts = append(c.Parts, part)
		}
		if len(c.Parts) > 0 {
			out = append(out, c)
		}
	}
	return out, nil
}

func (p *geminiProvider) buildBody(req CompletionRequest, _ bool) ([]byte, error) {
	contents, err := geminiContents(req.Messages)
	if err != nil {
		return nil, err
	}
	gen := map[string]any{"maxOutputTokens": req.MaxTokens}
	if req.Temperature != nil {
		gen["temperature"] = *req.Temperature
	}
	if len(req.Stop) > 0 {
		gen["stopSequences"] = req.Stop
	}
	mode := req.Thinking
	if mode == "" {
		mode = p.cfg.ThinkingType
	}
	// Some models require reasoning. Suppress summaries without forcing an
	// unsupported zero budget on those models.
	if mode != "" || p.cfg.ReasoningEffort != "" {
		thinking := map[string]any{"includeThoughts": mode == "enabled"}
		if mode == "disabled" {
			if strings.HasPrefix(p.model, "gemini-2.5-flash") {
				thinking["thinkingBudget"] = 0
			}
		} else if p.cfg.ReasoningEffort != "" {
			thinking["thinkingLevel"] = strings.ToUpper(p.cfg.ReasoningEffort)
		}
		gen["thinkingConfig"] = thinking
	}
	// Keep conversation history in the SDK and opt out of request logging
	// even when the Google project enables it by default.
	body := map[string]any{"contents": contents, "generationConfig": gen, "store": false}
	if sys := joinSystem(req.System); sys != "" {
		body["systemInstruction"] = geminiContent{Parts: []geminiPart{{Text: &sys}}}
	}
	if len(req.Tools) > 0 {
		var decls []map[string]any
		for _, t := range req.Tools {
			d := map[string]any{"name": t.Name, "description": t.Description}
			if len(t.InputSchema) > 0 {
				d["parametersJsonSchema"] = t.InputSchema
			}
			decls = append(decls, d)
		}
		body["tools"] = []any{map[string]any{"functionDeclarations": decls}}
	}
	return json.Marshal(body)
}

func (p *geminiProvider) send(ctx context.Context, req CompletionRequest, stream bool) (*modelResponse, error) {
	if req.MaxTokens == 0 {
		req.MaxTokens = 8192
	}
	if req.MaxTokens < 0 {
		return nil, fmt.Errorf("gemini: invalid max tokens")
	}
	body, err := p.cfg.mediaBody(ctx, req, stream, p.buildBody)
	if err != nil {
		return nil, err
	}
	endpoint := strings.TrimRight(p.cfg.BaseURL, "/") + "/models/" + url.PathEscape(p.model)
	method, accept := ":generateContent", "application/json"
	if stream {
		method, accept = ":streamGenerateContent?alt=sse", "text/event-stream"
	}
	return doStream(ctx, p.cfg, endpoint+method, body, req.MaxTokens, func(r *http.Request) {
		r.Header.Set("Content-Type", "application/json")
		r.Header.Set("Accept", accept)
		r.Header.Set("x-goog-api-key", p.cfg.APIKey)
	}, "gemini")
}
