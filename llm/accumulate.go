package llm

import (
	"encoding/json"
	"strings"
)

// Accumulator reassembles a complete assistant Message from a stream of
// normalized StreamEvents. The harness feeds every event to Add; once the
// stream ends, Message returns the finished assistant turn (text, thinking, and
// tool_use blocks in arrival order).
type Accumulator struct {
	blocks     []ContentBlock
	toolInputs []*strings.Builder
	toolSigs   []string // ThoughtSignature for the tool_use block at the same index as toolInputs
	// toolPos maps provider indices to positions in toolInputs and toolSigs.
	toolPos    map[int]int
	textBuf    *strings.Builder
	thinkBuf   *strings.Builder
	thinkSig   string // signature for the current thinking block
	StopReason string
	Usage      Usage
}

// NewAccumulator returns an empty Accumulator.
func NewAccumulator() *Accumulator { return &Accumulator{} }

// Add folds one event into the accumulator.
func (a *Accumulator) Add(ev StreamEvent) {
	// Signed Gemini parts must retain their exact boundaries during replay.
	if ev.PartSignature != "" && (ev.Type == SETextDelta || ev.Type == SEThinkingDelta) {
		a.flushText()
		a.flushThinking()
		b := TextBlock(ev.Text)
		if ev.Type == SEThinkingDelta {
			b = ContentBlock{Type: BlockThinking, Thinking: ev.Text}
		}
		b.ThoughtSignature = ev.PartSignature
		a.blocks = append(a.blocks, b)
		return
	}
	switch ev.Type {
	case SEMessageStart:
		a.Usage.Add(ev.Usage)
	case SETextDelta:
		if a.textBuf == nil {
			a.flushThinking()
			a.textBuf = &strings.Builder{}
		}
		a.textBuf.WriteString(ev.Text)
	case SEThinkingDelta:
		if a.thinkBuf == nil {
			a.flushText()
			a.thinkBuf = &strings.Builder{}
		}
		a.thinkBuf.WriteString(ev.Text)
	case SEThinkingSignature:
		a.thinkSig = ev.Text
	case SEToolUseStart:
		a.flushText()
		a.flushThinking()
		a.blocks = append(a.blocks, ContentBlock{Type: BlockToolUse, ID: ev.ToolID, Name: ev.ToolName})
		a.toolInputs = append(a.toolInputs, &strings.Builder{})
		a.toolSigs = append(a.toolSigs, "")
		if a.toolPos == nil {
			a.toolPos = map[int]int{}
		}
		a.toolPos[ev.ToolIndex] = len(a.toolSigs) - 1
	case SEToolInputJSON:
		if ev.HasToolIndex || ev.ToolIndex != 0 {
			if pos, ok := a.toolPos[ev.ToolIndex]; ok {
				a.toolInputs[pos].WriteString(ev.Text)
			}
		} else if n := len(a.toolInputs); n > 0 {
			a.toolInputs[n-1].WriteString(ev.Text)
		}
	case SEToolUseSignature:
		// A signature can arrive after another call has started.
		if pos, ok := a.toolPos[ev.ToolIndex]; ok {
			a.toolSigs[pos] = ev.Text
		} else if n := len(a.toolSigs); n > 0 {
			a.toolSigs[n-1] = ev.Text
		}
	case SEMessageDelta:
		if ev.StopReason != "" {
			a.StopReason = ev.StopReason
		}
		a.Usage.MergeEcho(ev.Usage)
	case SEMessageStop:
		a.flushText()
		a.flushThinking()
	}
}

func (a *Accumulator) flushText() {
	if a.textBuf != nil {
		if s := a.textBuf.String(); s != "" {
			a.blocks = append(a.blocks, TextBlock(s))
		}
		a.textBuf = nil
	}
}

func (a *Accumulator) flushThinking() {
	if a.thinkBuf != nil {
		if s := a.thinkBuf.String(); s != "" {
			a.blocks = append(a.blocks, ContentBlock{
				Type:      BlockThinking,
				Thinking:  s,
				Signature: a.thinkSig,
			})
		}
		a.thinkBuf = nil
		a.thinkSig = ""
	}
}

// ToolInput returns the original arguments for the given tool call position
// in Message().ToolUses(), including malformed JSON.
func (a *Accumulator) ToolInput(position int) json.RawMessage {
	return json.RawMessage(a.toolInputs[position].String())
}

// Message finalizes and returns the assembled assistant message. Partial tool
// inputs are validated; malformed JSON falls back to "{}".
func (a *Accumulator) Message() Message {
	a.flushText()
	a.flushThinking()
	ti := 0
	out := make([]ContentBlock, len(a.blocks))
	for i, b := range a.blocks {
		if b.Type == BlockToolUse {
			raw := strings.TrimSpace(a.toolInputs[ti].String())
			if raw == "" || !json.Valid([]byte(raw)) {
				raw = "{}"
			}
			b.Input = json.RawMessage(raw)
			b.ThoughtSignature = a.toolSigs[ti]
			ti++
		}
		out[i] = b
	}
	return Message{Role: RoleAssistant, Content: out}
}
