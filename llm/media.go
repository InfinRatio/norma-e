package llm

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"slices"
)

func AudioBlock(mime, data string) ContentBlock {
	return ContentBlock{Type: BlockAudio, Source: &BlockSource{Type: "base64", MediaType: mime, Data: data}}
}

func VideoBlock(mime, data string) ContentBlock {
	return ContentBlock{Type: BlockVideo, Source: &BlockSource{Type: "base64", MediaType: mime, Data: data}}
}

func (b ContentBlock) IsMedia() bool {
	switch b.Type {
	case BlockImage, BlockDocument, BlockAudio, BlockVideo:
		return true
	}
	return false
}

func (b ContentBlock) MediaReference() string {
	if b.Source == nil || b.Source.Type != "stored" {
		return ""
	}
	return fmt.Sprintf("[%s %s media_id=%s]", b.Type, b.Source.MediaType, b.Source.FileID)
}

// MapMedia rewrites only the request copy, including attachments inside tool results.
// A replacement is not visited again. Callbacks must not mutate their inputs.
func MapMedia(blocks []ContentBlock, fn func(ContentBlock) ([]ContentBlock, error)) ([]ContentBlock, error) {
	var out []ContentBlock
	for i, b := range blocks {
		if !b.IsMedia() && b.Type != BlockToolResult {
			if out != nil {
				out = append(out, b)
			}
			continue
		}
		if out == nil {
			out = make([]ContentBlock, i, len(blocks))
			copy(out, blocks[:i])
		}
		if b.Type == BlockToolResult {
			var err error
			b.Content, err = MapMedia(b.Content, fn)
			if err != nil {
				return nil, err
			}
			out = append(out, b)
		} else {
			parts, err := fn(b)
			if err != nil {
				return nil, err
			}
			out = append(out, parts...)
		}
	}
	if out == nil {
		return blocks, nil
	}
	return out, nil
}

var ErrMediaBudget = errors.New("llm: media budget exceeded or unknown")
var ErrUnsupportedMedia = errors.New("llm: unsupported attachment")

// MediaPolicy is opt-in. Nonzero limits apply across the entire outgoing request.
// Supports can further restrict built-in wire support for a particular model.
// Resolve is called once per unsupported attachment, never recursively.
type MediaPolicy struct {
	// Enable only on Chat endpoints that accept these specific part types.
	ChatInputAudio bool
	ChatVideoURL   bool
	Supports       func(ContentBlock) bool
	Resolve        func(context.Context, ContentBlock) ([]ContentBlock, error)

	MaxRequestBytes int
	MaxImages       int
	MaxMediaTokens  int
	MaxAudioSeconds int
	MaxVideoFrames  int
	Measure         func(ContentBlock) MediaCost
}

// MediaCost supplies conservative whole-unit bounds for a single wire attachment.
// Missing or non-positive measurements fail closed for the corresponding limit.
type MediaCost struct{ Tokens, AudioSeconds, VideoFrames int }

func (cfg Config) supportsMedia(b ContentBlock) bool {
	s := b.Source
	if s == nil || s.Type == "stored" {
		return false
	}
	p := cfg.Media
	if p != nil && p.Supports != nil && !p.Supports(b) {
		return false
	}
	switch cfg.Format {
	case FormatGemini:
		return geminiSupports(b)
	case FormatOpenAI:
		switch b.Type {
		case BlockAudio:
			return p != nil && p.ChatInputAudio && s.Type == "base64" && s.Data != "" && audioFormat(s.MediaType) != ""
		case BlockVideo:
			return p != nil && p.ChatVideoURL && ((s.Type == "url" && s.URL != "") || (s.Type == "base64" && s.MediaType == "video/mp4" && s.Data != ""))
		}
		return oaMediaPart(b).Type != "text"
	case FormatOpenAIResponses:
		return orMediaPart(b).Type != "input_text"
	case FormatAnthropic:
		return (b.Type == BlockImage || b.Type == BlockDocument) && anthropicMediaSource(b) != nil
	}
	return false
}

func audioFormat(mime string) string {
	switch mime {
	case "audio/wav":
		return "wav"
	case "audio/mp3", "audio/mpeg":
		return "mp3"
	}
	return ""
}

// Avoid copying text/tool histories when the caller uses legacy defaults.
func needsMediaCheck(blocks []ContentBlock) bool {
	for _, b := range blocks {
		if b.Type == BlockAudio || b.Type == BlockVideo {
			return true
		}
		if b.IsMedia() && b.Source != nil && b.Source.Type == "stored" {
			return true
		}
		if b.Type == BlockToolResult && needsMediaCheck(b.Content) {
			return true
		}
	}
	return false
}

func (cfg Config) mediaBody(ctx context.Context, req CompletionRequest, stream bool, build func(CompletionRequest, bool) ([]byte, error)) ([]byte, error) {
	p := cfg.Media
	if p == nil {
		for _, m := range req.Messages {
			if needsMediaCheck(m.Content) {
				return nil, ErrUnsupportedMedia
			}
		}
		return build(req, stream)
	}
	var images, tokens, seconds, frames int
	if p.MaxRequestBytes < 0 || p.MaxImages < 0 || p.MaxMediaTokens < 0 || p.MaxAudioSeconds < 0 || p.MaxVideoFrames < 0 {
		return nil, ErrMediaBudget
	}
	charge := func(limit int, used *int, n int) error {
		if limit == 0 {
			return nil
		}
		if n <= 0 || n > limit-*used {
			return ErrMediaBudget
		}
		*used += n
		return nil
	}
	check := func(b ContentBlock) error {
		if b.Source.Type == "base64" {
			if p.MaxRequestBytes > 0 && len(b.Source.Data) > p.MaxRequestBytes {
				return ErrMediaBudget
			}
			if _, err := base64.StdEncoding.DecodeString(b.Source.Data); err != nil {
				return ErrUnsupportedMedia
			}
		}

		var cost MediaCost
		if p.Measure != nil {
			cost = p.Measure(b)
		}
		if err := charge(p.MaxMediaTokens, &tokens, cost.Tokens); err != nil {
			return err
		}
		switch b.Type {
		case BlockImage:
			return charge(p.MaxImages, &images, 1)
		case BlockAudio:
			return charge(p.MaxAudioSeconds, &seconds, cost.AudioSeconds)
		case BlockVideo:
			return charge(p.MaxVideoFrames, &frames, cost.VideoFrames)
		}
		return nil
	}
	req.Messages = slices.Clone(req.Messages)
	for i, m := range req.Messages {
		content, err := MapMedia(m.Content, func(b ContentBlock) ([]ContentBlock, error) {
			if b.Source != nil && b.Source.Type == "stored" {
				return nil, fmt.Errorf("%w: missing session media store", ErrUnsupportedMedia)
			}
			if cfg.supportsMedia(b) {
				if err := check(b); err != nil {
					return nil, err
				}
				return []ContentBlock{b}, nil
			}
			if p.Resolve == nil {
				return nil, fmt.Errorf("%w: %s for %s", ErrUnsupportedMedia, b.Type, cfg.Format)
			}
			parts, err := p.Resolve(ctx, b)
			if err != nil {
				return nil, fmt.Errorf("resolve %s: %w", b.Type, err)
			}
			if len(parts) == 0 {
				return nil, ErrUnsupportedMedia
			}
			out := []ContentBlock{TextBlock("[converted " + string(b.Type) + " attachment]")}
			for _, part := range parts {
				if part.IsMedia() {
					if !cfg.supportsMedia(part) {
						return nil, ErrUnsupportedMedia
					}
					if err := check(part); err != nil {
						return nil, err
					}
				} else if part.Type != BlockText || part.Text == "" {
					return nil, ErrUnsupportedMedia
				}
				out = append(out, part)
			}
			return out, nil
		})
		if err != nil {
			return nil, err
		}
		req.Messages[i].Content = content
	}
	body, err := build(req, stream)
	if err == nil && p.MaxRequestBytes > 0 && len(body) > p.MaxRequestBytes {
		return nil, ErrMediaBudget
	}
	return body, err
}
