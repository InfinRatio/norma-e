package llm

import (
	"encoding/json"
	"net/http"
)

// modelResponse keeps the reservation with the exact attempt that produced
// this body, including attempts discarded by an empty-completion retry.
type modelResponse struct {
	*http.Response
	charge *TokenAttempt
}

// outputReported distinguishes an explicit zero from an omitted count.
// Only decode a second time for zero-output replies with metering enabled.
func (a *TokenAttempt) outputReported(raw []byte, format Format, u Usage) bool {
	return a != nil && explicitlyReportedOutput(raw, format, u)
}

func explicitlyReportedOutput(raw []byte, format Format, u Usage) bool {
	if u.OutputTokens != 0 {
		return true
	}
	type counts struct {
		Output     *int `json:"output_tokens"`
		Completion *int `json:"completion_tokens"`
	}
	var frame struct {
		Usage    counts `json:"usage"`
		Response struct {
			Usage counts `json:"usage"`
		} `json:"response"`
	}
	if json.Unmarshal(raw, &frame) != nil {
		return false
	}
	switch format {
	case FormatOpenAI:
		return frame.Usage.Completion != nil
	case FormatOpenAIResponses:
		return frame.Usage.Output != nil || frame.Response.Usage.Output != nil
	default:
		return frame.Usage.Output != nil
	}
}

func (r *modelResponse) complete(raw []byte, format Format, parse func([]byte) (Message, string, Usage, error)) (Message, string, Usage, error) {
	msg, stop, u, err := parse(raw)
	if err == nil && r.charge.outputReported(raw, format, u) {
		err = r.charge.Confirm(u)
	}
	return msg, stop, u, err
}

// AnthropicMeter tracks a single Messages stream. Server tools use the
// same accounting as the native provider, even if they discard model text.
type AnthropicMeter struct {
	// ObserveUsage enables tracking even without a TokenAttempt.
	ObserveUsage     bool
	Attempt          *TokenAttempt
	usage            Usage
	output           bool
	terminal         bool
	settlementFailed bool
}

// AnthropicUsageObservation is a read-only snapshot of a Messages stream.
// Usage contains even partial normalized counts; Known requires trustworthy
// final usage and message_stop. Terminal does not imply usage is known.
// SettlementFailed signals a meter error (which can include a bound breach
// already recorded by the meter), not permission to settle a second time.
type AnthropicUsageObservation struct {
	Usage            Usage
	Known            bool
	Terminal         bool
	SettlementFailed bool
}

// Observation reports the same accounting used for TokenAttempt.Confirm.
// Set ObserveUsage to inspect it when no TokenAttempt was configured.
func (m *AnthropicMeter) Observation() AnthropicUsageObservation {
	return AnthropicUsageObservation{
		Usage: m.usage, Known: m.terminal && m.output && reliableUsage(m.usage),
		Terminal: m.terminal, SettlementFailed: m.settlementFailed,
	}
}

func (m *AnthropicMeter) observe(ev StreamEvent, data string) error {
	if m.terminal || (m.Attempt == nil && !m.ObserveUsage) {
		return nil
	}
	switch ev.Type {
	case SEMessageStart, SEMessageDelta:
		m.usage.MergeEcho(ev.Usage)
		if ev.Type == SEMessageDelta && explicitlyReportedOutput([]byte(data), FormatAnthropic, ev.Usage) {
			m.output = true
		}
	case SEMessageStop:
		m.terminal = true
		if m.Observation().Known {
			err := m.Attempt.Confirm(m.usage)
			m.settlementFailed = err != nil
			return err
		}
	}
	return nil
}

// ObserveFrame accepts an Anthropic SSE data payload, without the data: prefix.
func (m *AnthropicMeter) ObserveFrame(data string) error {
	if m.Attempt == nil && !m.ObserveUsage {
		return nil
	}
	ev, ok, err := parseAnthropicFrame(data)
	if err != nil || !ok {
		return err
	}
	return m.observe(ev, data)
}
