package memory

import (
	"slices"
	"strings"
	"time"

	"github.com/InfinRatio/norma-e/llm"
)

const injectionHeader = "Relevant memories (saved earlier):\n"

// Inject attaches whole memories in rank order. Separate blocks let the
// request builder identify injected text without parsing the user's prompt.
func Inject(input string, mems []Memory, now time.Time, maxBytes int, separate bool) llm.Message {
	msg := llm.UserText(input)
	if !separate && maxBytes <= 0 {
		if len(mems) > 0 {
			msg.Content[0].Text += "\n\n" + RenderForInjection(mems, now)
		}
		return msg
	}
	used := 0
	for _, m := range mems {
		part := "\n\n" + RenderForInjection([]Memory{m}, now)
		if !separate && used > 0 {
			part = strings.TrimPrefix(part, "\n\n"+injectionHeader)
		}
		if maxBytes > 0 && len(part) > maxBytes-used {
			continue
		}
		used += len(part)
		if separate {
			msg.Content = append(msg.Content, llm.TextBlock(part))
		} else {
			msg.Content[0].Text += part
		}
	}
	return msg
}

// DeduplicateInjections keeps the first visible copy of each version.
// Changed content or age, including a return to a previous version, refreshes
// the copy. Never edit stored messages or infer injections from inline prose.
func DeduplicateInjections(msgs []llm.Message) []llm.Message {
	latest := map[string]string{}
	out := msgs
	copied := false
	for i, m := range msgs {
		if m.Role != llm.RoleUser || len(m.Content) < 2 || (!m.Content[0].IsMedia() && (m.Content[0].Type != llm.BlockText || strings.TrimSpace(m.Content[0].Text) == "")) {
			continue
		}
		var kept []llm.ContentBlock
		j := 1
		for i, b := range m.Content {
			if b.IsMedia() {
				j = i + 1
			}
		}
		if j > 1 {
			for j < len(m.Content) && m.Content[j].Type == llm.BlockText && !strings.HasPrefix(m.Content[j].Text, "\n\n"+injectionHeader) {
				j++
			}
		}
		for ; j < len(m.Content); j++ {
			b := m.Content[j]
			rest, ok := strings.CutPrefix(b.Text, "\n\n"+injectionHeader+"\n--- ")
			if b.Type != llm.BlockText || !ok {
				break
			}
			heading, _, ok := strings.Cut(rest, "\n")
			pos := strings.LastIndex(heading, " (saved ")
			if !ok || pos <= 0 || !strings.HasSuffix(heading, ") ---") {
				break
			}
			name := heading[:pos]
			if latest[name] == b.Text {
				if kept == nil {
					kept = slices.Clone(m.Content[:j])
				}
			} else {
				latest[name] = b.Text
				if kept != nil {
					kept = append(kept, b)
				}
			}
		}
		if kept != nil {
			if !copied {
				out = slices.Clone(msgs)
				copied = true
			}
			out[i].Content = append(kept, m.Content[j:]...)
		}
	}
	return out
}
