package agentcore

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"slices"

	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/tool"
)

// MediaOptions enables out-of-line storage of inline attachments. URL and
// provider file references remain untouched. No conversion runs by default.
type MediaOptions struct {
	Store          MediaStore
	EnableRecall   bool
	MaxRecallBytes int
	// KeepRecent counts projected messages (including tool and assistant turns).
	// Zero disables age-based eviction. Pin overrides eviction and deduplication.
	KeepRecent  int
	Deduplicate bool
	Pin         func(llm.ContentBlock) bool
	// Preview may supply a thumbnail, key frames or an existing description
	// for an older reference. It receives a stored block, not the payload.
	Preview func(context.Context, llm.ContentBlock) ([]llm.ContentBlock, error)
	// Clip is an optional host implementation for time-range recall.
	Clip func(context.Context, llm.ContentBlock, float64, float64) (llm.ContentBlock, error)
}

type sessionMedia struct {
	MediaOptions
	known  map[string]llm.ContentBlock
	active map[*llm.BlockSource]bool // user attachments for the current prompt
}

func (m *sessionMedia) reset(msgs []llm.Message) {
	m.active = nil
	m.known = map[string]llm.ContentBlock{}
	for _, msg := range msgs {
		_, _ = llm.MapMedia(msg.Content, func(b llm.ContentBlock) ([]llm.ContentBlock, error) {
			if b.Source != nil && b.Source.Type == "stored" {
				m.known[b.Source.FileID] = b
			}
			return nil, nil
		})
	}
}

// Archive runs before appending a user or tool message to the transcript.
func (m *sessionMedia) Archive(ctx context.Context, msg llm.Message) (llm.Message, error) {
	var added []llm.ContentBlock
	blocks, err := llm.MapMedia(msg.Content, func(b llm.ContentBlock) ([]llm.ContentBlock, error) {
		if b.Source == nil || b.Source.Type == "stored" {
			return nil, errors.New("media: missing or untrusted source")
		}
		if b.Source.Type == "base64" {
			data, err := base64.StdEncoding.DecodeString(b.Source.Data)
			if err != nil || len(data) == 0 {
				return nil, errors.New("media: invalid inline data")
			}
			id := digest(data)
			if err = m.Store.Put(ctx, id, data); err != nil {
				return nil, err
			}
			src := *b.Source
			src.Type, src.FileID, src.Data = "stored", id, ""
			b.Source = &src
			added = append(added, b)
		}
		return []llm.ContentBlock{b}, nil
	})
	if err != nil {
		return llm.Message{}, err
	}
	for _, b := range added {
		m.known[b.Source.FileID] = b
	}
	msg.Content = blocks
	return msg, nil
}

func (m *sessionMedia) load(ctx context.Context, b llm.ContentBlock) (llm.ContentBlock, error) {
	src := *b.Source
	if _, ok := m.known[src.FileID]; !ok {
		return llm.ContentBlock{}, errors.New("media: unknown session attachment")
	}
	data, err := m.Store.Get(ctx, src.FileID)
	if err != nil {
		return llm.ContentBlock{}, err
	}
	if digest(data) != src.FileID {
		return llm.ContentBlock{}, errors.New("media: invalid content digest")
	}
	src.Type, src.FileID, src.Data = "base64", "", base64.StdEncoding.EncodeToString(data)
	b.Source = &src
	return b, nil
}

// View runs after the context manager. Preserve the newest message in full,
// including intentional repetitions within it. Never rewrite the transcript.
func (m *sessionMedia) View(ctx context.Context, msgs []llm.Message) ([]llm.Message, error) {
	out := slices.Clone(msgs)
	seen := map[string]int{}
	for i := len(out) - 1; i >= 0; i-- {
		blocks, err := llm.MapMedia(out[i].Content, func(b llm.ContentBlock) ([]llm.ContentBlock, error) {
			if b.Source == nil || b.Source.Type != "stored" {
				return []llm.ContentBlock{b}, nil
			}
			id := b.Source.FileID
			latest, duplicate := seen[id]
			newer := duplicate && latest > i
			if !duplicate {
				seen[id] = i
			}
			old := m.KeepRecent > 0 && len(out)-i > m.KeepRecent
			if !m.active[b.Source] && (old || m.Deduplicate && newer) && (m.Pin == nil || !m.Pin(b)) {
				parts := []llm.ContentBlock{llm.TextBlock(b.MediaReference())}
				if !newer && m.Preview != nil {
					preview, err := m.Preview(ctx, b)
					if err != nil {
						return nil, err
					}
					for _, p := range preview {
						if p.Type != llm.BlockText && (!p.IsMedia() || p.Source == nil || p.Source.Type == "stored") {
							return nil, llm.ErrUnsupportedMedia
						}
					}
					parts = append(parts, preview...)
				}
				return parts, nil
			}
			loaded, err := m.load(ctx, b)
			return []llm.ContentBlock{loaded}, err
		})
		if err != nil {
			return nil, err
		}
		out[i].Content = blocks
	}
	return out, nil
}

func (m *sessionMedia) recallTool() tool.CoreTool {
	props := map[string]any{"id": map[string]any{"type": "string"}}
	if m.Clip != nil {
		for _, key := range []string{"start_seconds", "end_seconds"} {
			props[key] = map[string]any{"type": "number"}
		}
	}
	return tool.Build(tool.Spec{Name: "RecallMedia", Description: "Retrieve a stored attachment by media_id from this session.",
		Schema:   map[string]any{"type": "object", "properties": props, "required": []any{"id"}, "additionalProperties": false},
		ReadOnly: func(json.RawMessage) bool { return true },
		Run: func(ctx context.Context, raw json.RawMessage, _ *tool.ToolContext) (tool.Result, error) {
			var in struct {
				ID    string
				Start *float64 `json:"start_seconds"`
				End   *float64 `json:"end_seconds"`
			}
			if json.Unmarshal(raw, &in) != nil {
				return tool.Errorf("invalid media request"), nil
			}
			b, ok := m.known[in.ID]
			if !ok {
				return tool.Errorf("unknown session attachment"), nil
			}
			clip := in.Start != nil || in.End != nil
			if clip && (m.Clip == nil || in.Start == nil || in.End == nil || *in.Start < 0 || *in.End <= *in.Start || (b.Type != llm.BlockAudio && b.Type != llm.BlockVideo)) {
				return tool.Errorf("invalid media interval"), nil
			}
			b, err := m.load(ctx, b)
			if err != nil {
				return tool.Errorf("attachment unavailable"), nil
			}
			if clip {
				b, err = m.Clip(ctx, b, *in.Start, *in.End)
				if err != nil || !b.IsMedia() || b.Source == nil || b.Source.Type != "base64" {
					return tool.Errorf("clip unavailable"), nil
				}
			}
			if m.MaxRecallBytes != 0 {
				data, err := base64.StdEncoding.DecodeString(b.Source.Data)
				if err != nil || len(data) > m.MaxRecallBytes {
					return tool.Errorf("attachment exceeds recall limit"), nil
				}
			}
			return tool.Result{Content: []llm.ContentBlock{b}}, nil
		}})
}
