package llm_test

import (
	"context"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/InfinRatio/norma-e/agentcore"
	"github.com/InfinRatio/norma-e/compaction"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/subagent"
)

type memoryTransport func(*http.Request) (*http.Response, error)

func (f memoryTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
func response(code int, body string) *http.Response {
	return &http.Response{StatusCode: code, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}
}
func newMeter(t *testing.T, total, input int64) *llm.TokenMeter {
	t.Helper()
	m, err := llm.NewTokenMeter(map[string]llm.TokenLimit{"m": {Total: total, MaxInput: input}})
	if err != nil {
		t.Fatal(err)
	}
	return m
}
func snapshot(t *testing.T, m *llm.TokenMeter) llm.TokenUsage {
	t.Helper()
	s, err := m.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	return s["m"]
}
func metered(t *testing.T, m *llm.TokenMeter, f llm.Format, rt memoryTransport) llm.Provider {
	t.Helper()
	p, err := llm.NewProvider(llm.Config{Format: f, APIKey: "fixture", BaseURL: "https://fixture.invalid", Model: "m", HTTPClient: &http.Client{Transport: rt}, Meter: m, RetryInterval: time.Nanosecond, EmptyResponseInterval: time.Nanosecond})
	if err != nil {
		t.Fatal(err)
	}
	return p
}
func invoke(ctx context.Context, p llm.Provider, stream bool) (llm.Usage, error) {
	req := llm.CompletionRequest{Messages: []llm.Message{llm.UserText("go")}, MaxTokens: 10}
	if !stream {
		_, _, u, err := p.Complete(ctx, req)
		return u, err
	}
	acc := llm.NewAccumulator()
	for ev, err := range p.Stream(ctx, req) {
		if err != nil {
			return acc.Usage, err
		}
		acc.Add(ev)
	}
	return acc.Usage, nil
}

const chatOK = `{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":4}}}`
const chatSSE = "data: " + `{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":4}}}` + "\n\ndata: [DONE]\n\n"
const anthropicSSE = `data: {"type":"message_start","message":{"usage":{"input_tokens":2,"cache_read_input_tokens":4,"cache_creation_input_tokens":1,"output_tokens":1}}}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":2,"cache_read_input_tokens":4,"cache_creation_input_tokens":1,"output_tokens":2}}

data: {"type":"message_stop"}

`

func TestMeterProtocols(t *testing.T) {
	for _, tc := range []struct {
		format       llm.Format
		sync, stream string
	}{
		{llm.FormatOpenAI, chatOK, chatSSE},
		{llm.FormatAnthropic, `{"stop_reason":"end_turn","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":2,"cache_read_input_tokens":4,"cache_creation_input_tokens":1,"output_tokens":2}}`, anthropicSSE},
		{llm.FormatOpenAIResponses, `{"status":"completed","usage":{"input_tokens":7,"output_tokens":2,"input_tokens_details":{"cached_tokens":4}}}`, "event: response.completed\ndata: " + `{"type":"response.completed","response":{"usage":{"input_tokens":7,"output_tokens":2,"input_tokens_details":{"cached_tokens":4}}}}` + "\n\n"},
	} {
		t.Run(string(tc.format), func(t *testing.T) {
			m := newMeter(t, 29, 10)
			calls := 0
			p := metered(t, m, tc.format, func(*http.Request) (*http.Response, error) {
				calls++
				if calls == 1 {
					return response(200, tc.sync), nil
				}
				return response(200, tc.stream), nil
			})
			for _, stream := range []bool{false, true} {
				u, err := invoke(t.Context(), p, stream)
				if err != nil || u.InputTokens != 7 || u.OutputTokens != 2 {
					t.Fatalf("%+v %v", u, err)
				}
			}
			if _, err := invoke(t.Context(), p, true); !errors.Is(err, llm.ErrTokenBudget) || calls != 2 {
				t.Fatalf("calls=%d err=%v", calls, err)
			}
			s := snapshot(t, m)
			if s.Attempts != 2 || s.Confirmed != 2 || s.InputTokens != 14 || s.OutputTokens != 4 || s.CacheReadTokens != 8 || s.Reserved != 0 || (tc.format == llm.FormatAnthropic && s.CacheWriteTokens != 2) {
				t.Fatalf("%+v", s)
			}
		})
	}
}

func TestMeterEmptyRetriesCountEveryAttempt(t *testing.T) {
	for _, stream := range []bool{false, true} {
		m := newMeter(t, 27, 10)
		calls := 0
		p := metered(t, m, llm.FormatOpenAI, func(*http.Request) (*http.Response, error) {
			calls++
			body := chatOK
			if stream {
				body = chatSSE
			}
			if calls == 1 {
				body = strings.ReplaceAll(strings.ReplaceAll(body, `"ok"`, `""`), `"completion_tokens":2`, `"completion_tokens":0`)
			}
			return response(200, body), nil
		})
		u, err := invoke(t.Context(), p, stream)
		s := snapshot(t, m)
		if err != nil || calls != 2 || u.InputTokens != 7 || s.InputTokens != 14 || s.OutputTokens != 2 || s.Reserved != 0 {
			t.Fatalf("stream=%t calls=%d last=%+v total=%+v err=%v", stream, calls, u, s, err)
		}
	}
}

func TestMeterUncertainAndRetry(t *testing.T) {
	for _, tc := range []struct {
		code   int
		body   string
		stream bool
	}{
		{503, "busy", false}, {200, `{"choices":[{"message":{"content":"ok"}}],"usage":{"prompt_tokens":5}}`, false},
		{200, `{"choices":[{"message":{"content":"ok"}}]}`, false},
		{200, "data: " + `{"choices":[{"delta":{"content":"partial"}}]}` + "\n\n", true},
		{200, "{", false},
	} {
		m := newMeter(t, 39, 10)
		calls := 0
		p := metered(t, m, llm.FormatOpenAI, func(*http.Request) (*http.Response, error) { calls++; return response(tc.code, tc.body), nil })
		_, first := invoke(t.Context(), p, tc.stream)
		if tc.code == 503 && !errors.Is(first, llm.ErrTokenBudget) {
			t.Fatal(first)
		}
		_, err := invoke(t.Context(), p, false)
		if s := snapshot(t, m); !errors.Is(err, llm.ErrTokenBudget) || calls != 1 || s.Reserved != 20 || s.Confirmed != 0 {
			t.Fatalf("%+v calls=%d err=%v", s, calls, err)
		}
	}
}
func TestMeterConcurrentIsolation(t *testing.T) {
	m, err := llm.NewTokenMeter(map[string]llm.TokenLimit{"m": {Total: 100, MaxInput: 10}, "other": {Total: 20, MaxInput: 10}})
	if err != nil {
		t.Fatal(err)
	}
	var ok atomic.Int32
	var wg sync.WaitGroup
	for range 100 {
		wg.Go(func() {
			_, err := m.Reserve("m", 10)
			if err == nil {
				ok.Add(1)
			} else if !errors.Is(err, llm.ErrTokenBudget) {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	if ok.Load() != 5 || snapshot(t, m).Reserved != 100 {
		t.Fatal(ok.Load())
	}
	for _, model := range []string{"unknown", "m"} {
		if _, err := m.Reserve(model, 1); !errors.Is(err, llm.ErrTokenBudget) {
			t.Fatal(err)
		}
	}
	if _, err = m.Reserve("other", 0); !errors.Is(err, llm.ErrTokenBudget) {
		t.Fatal(err)
	}
	if _, err = m.Reserve("other", 10); err != nil {
		t.Fatal(err)
	}
}

func TestMeterDurable(t *testing.T) {
	path := filepath.Join(t.TempDir(), "ledger.json")
	limits := map[string]llm.TokenLimit{"m": {Total: 50, MaxInput: 10}}
	m, err := llm.CreateTokenMeter(path, limits)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = llm.CreateTokenMeter(path, limits); err == nil {
		t.Fatal("overwritten")
	}
	a, err := m.Reserve("m", 10)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = m.Reserve("m", 10); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err = a.Confirm(llm.Usage{InputTokens: 9, OutputTokens: 2}); err != nil {
			t.Fatal(err)
		}
	}
	m, err = llm.OpenTokenMeter(path, limits)
	if err != nil {
		t.Fatal(err)
	}
	if s := snapshot(t, m); s.Reserved != 20 || s.Confirmed != 1 || s.Attempts != 2 {
		t.Fatalf("%+v", s)
	}
	if _, err = m.Reserve("m", 10); !errors.Is(err, llm.ErrTokenBudget) {
		t.Fatal(err)
	}
	if _, err = llm.OpenTokenMeter(path, nil); err == nil {
		t.Fatal("limits downgraded")
	}
	if err = os.WriteFile(path, []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err = m.Reserve("m", 1); err == nil {
		t.Fatal("corrupt ledger reopened")
	}
}

func TestMeterSummaryAndWorkerShareAccount(t *testing.T) {
	m := newMeter(t, 32800, 10)
	calls := 0
	p := metered(t, m, llm.FormatOpenAI, func(r *http.Request) (*http.Response, error) {
		calls++
		if r.Header.Get("accept") == "application/json" {
			return response(200, chatOK), nil
		}
		return response(200, chatSSE), nil
	})
	sess := agentcore.NewSession(agentcore.Options{Provider: p, NonStreaming: true, MaxTokens: 10})
	defer sess.Close()
	for _, err := range sess.Prompt(t.Context(), "go") {
		if err != nil {
			t.Fatal(err)
		}
	}
	if _, err := compaction.ProviderSummarizer(p, 10, true)(t.Context(), []llm.Message{llm.UserText("history")}); err != nil {
		t.Fatal(err)
	}
	cfg := subagent.Config{Provider: p, Agents: map[string]subagent.Definition{"worker": {}}}
	if _, err := subagent.Run(t.Context(), cfg, "worker", "work", t.TempDir()); err != nil {
		t.Fatal(err)
	}
	if _, err := subagent.Run(t.Context(), cfg, "worker", "again", t.TempDir()); err == nil {
		t.Fatal("worker bypassed budget")
	}
	s := snapshot(t, m)
	if calls != 3 || s.InputTokens != 21 || s.OutputTokens != 6 || s.Confirmed != 3 || sess.Usage().InputTokens != 7 {
		t.Fatalf("calls %d, totals %+v session %+v", calls, s, sess.Usage())
	}
}

func TestMeterLatchAndCancellation(t *testing.T) {
	m := newMeter(t, 100, 10)
	calls := 0
	p := metered(t, m, llm.FormatOpenAI, func(*http.Request) (*http.Response, error) {
		calls++
		return response(200, strings.Replace(chatOK, `"prompt_tokens":7`, `"prompt_tokens":11`, 1)), nil
	})
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := invoke(ctx, p, false); !errors.Is(err, context.Canceled) || snapshot(t, m).Attempts != 0 {
		t.Fatal(err)
	}
	for range 2 {
		if _, err := invoke(t.Context(), p, false); !errors.Is(err, llm.ErrTokenBudget) {
			t.Fatal(err)
		}
	}
	if s := snapshot(t, m); !s.Breached || calls != 1 || s.InputTokens != 11 {
		t.Fatalf("calls=%d %+v", calls, s)
	}
}

func TestMeterAbandonedStreamAndStatsOnly(t *testing.T) {
	m := newMeter(t, 20, 10)
	p := metered(t, m, llm.FormatOpenAI, func(*http.Request) (*http.Response, error) { return response(200, chatSSE), nil })
	for range p.Stream(t.Context(), llm.CompletionRequest{MaxTokens: 10}) {
		break
	}
	if s := snapshot(t, m); s.Reserved != 20 || s.Confirmed != 0 {
		t.Fatalf("%+v", s)
	}
	stats, err := llm.NewTokenMeter(nil)
	if err != nil {
		t.Fatal(err)
	}
	a, err := stats.Reserve("m", 0)
	if err != nil {
		t.Fatal(err)
	}
	if err = a.Confirm(llm.Usage{InputTokens: 8, OutputTokens: 1}); err != nil {
		t.Fatal(err)
	}
	if s := snapshot(t, stats); s.InputTokens != 8 || s.Attempts != 1 || s.Reserved != 0 {
		t.Fatalf("%+v", s)
	}
}

func TestMeterAttemptsAreIdempotentAcrossCopies(t *testing.T) {
	m := newMeter(t, 40, 10)
	a, err := m.Reserve("m", 10)
	if err != nil {
		t.Fatal(err)
	}
	b := *a
	if _, err = m.Reserve("m", 10); err != nil {
		t.Fatal(err)
	}
	for _, x := range []*llm.TokenAttempt{a, &b} {
		if err = x.Confirm(llm.Usage{InputTokens: 5}); err != nil {
			t.Fatal(err)
		}
	}
	if s := snapshot(t, m); s.Confirmed != 1 || s.Reserved != 20 {
		t.Fatalf("%+v", s)
	}
}

func TestMeterBlocksEmptyRetryBeforeDispatch(t *testing.T) {
	for _, stream := range []bool{false, true} {
		m := newMeter(t, 26, 10)
		calls := 0
		p := metered(t, m, llm.FormatOpenAI, func(*http.Request) (*http.Response, error) {
			calls++
			body := chatOK
			if stream {
				body = chatSSE
			}
			return response(200, strings.ReplaceAll(strings.ReplaceAll(body, `"ok"`, `""`), `"completion_tokens":2`, `"completion_tokens":0`)), nil
		})
		_, err := invoke(t.Context(), p, stream)
		if s := snapshot(t, m); !errors.Is(err, llm.ErrTokenBudget) || calls != 1 || s.InputTokens != 7 || s.Reserved != 0 {
			t.Fatalf("calls=%d err=%v stats=%+v", calls, err, s)
		}
	}
}

func TestMeterBlocksRedirectReplays(t *testing.T) {
	m := newMeter(t, 100, 10)
	calls := 0
	p := metered(t, m, llm.FormatOpenAI, func(*http.Request) (*http.Response, error) {
		calls++
		r := response(http.StatusTemporaryRedirect, "")
		r.Header.Set("Location", "/second")
		return r, nil
	})
	if _, err := invoke(t.Context(), p, false); err == nil || calls != 1 || snapshot(t, m).Reserved != 20 {
		t.Fatalf("calls=%d err=%v", calls, err)
	}
}
