package tool

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/InfinRatio/norma-e/internal/runmeta"
	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/transcript"
)

const observedSearchStart = `data: {"type":"message_start","message":{"usage":{"input_tokens":7,"cache_read_input_tokens":3,"cache_creation_input_tokens":2,"output_tokens":1}}}
`
const observedSearchHit = `data: {"type":"content_block_start","content_block":{"type":"web_search_tool_result","content":[{"url":"https://first.invalid"}]}}
`
const observedSearchError = `data: {"type":"content_block_start","content_block":{"type":"web_search_tool_result","content":[{"error_code":"unavailable"}]}}
`
const observedSearchStop = `data: {"type":"message_stop"}
`

func observedSearchDelta(output int) string {
	return fmt.Sprintf("data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":7,\"cache_read_input_tokens\":3,\"cache_creation_input_tokens\":2,\"output_tokens\":%d}}\n", output)
}

func TestModelSearchObservation(t *testing.T) {
	for _, tc := range []struct {
		name, body       string
		httpStatus       int
		known, wantError bool
		output           int
		outcome          ModelSearchOutcome
	}{
		{"final usage", observedSearchStart + observedSearchHit + observedSearchDelta(5) + observedSearchStop, 200, true, false, 5, ModelSearchCompleted},
		{"reported zero output", observedSearchStart + observedSearchHit + observedSearchDelta(0) + observedSearchStop, 200, true, false, 0, ModelSearchCompleted},
		{"partial stream", observedSearchStart + observedSearchHit + observedSearchDelta(5), 200, false, false, 5, ModelSearchUnknown},
		{"missing output count", observedSearchStart + observedSearchHit + observedSearchStop, 200, false, false, 0, ModelSearchCompleted},
		{"HTTP failure", "temporarily unavailable", 503, false, true, 0, ModelSearchFailed},
		{"server tool failure with usage", observedSearchStart + observedSearchError + observedSearchDelta(4) + observedSearchStop, 200, true, true, 4, ModelSearchFailed},
		{"provider failure without final usage", observedSearchStart + `data: {"type":"error","error":{"message":"lost"}}
`, 200, false, true, 0, ModelSearchUnknown},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			var started atomic.Bool
			var start ModelSearchAttempt
			var final ModelSearchResult
			finishes := 0
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				if !started.Load() {
					t.Error("attempt was not observed before dispatch")
				}
				calls.Add(1)
				w.WriteHeader(tc.httpStatus)
				fmt.Fprint(w, tc.body)
			}))
			defer server.Close()
			meter, err := llm.NewTokenMeter(map[string]llm.TokenLimit{"search": {Total: 1124, MaxInput: 100}})
			if err != nil {
				t.Fatal(err)
			}
			ctx := runmeta.WithRun(transcript.WithSessionID(t.Context(), "session"), runmeta.Info{
				RunID: "child", ParentRunID: "parent", ParentToolUseID: "delegate", SessionID: "session", AgentType: "worker", TaskIndex: 2,
			})
			ctx = runmeta.WithTool(ctx, "search-tool")
			observer := ModelSearchObserver{
				OnStart: func(_ context.Context, a ModelSearchAttempt) error { start = a; started.Store(true); return nil },
				OnFinish: func(ctx context.Context, r ModelSearchResult) error {
					if ctx.Err() != nil {
						t.Error("finish context should permit persistence")
					}
					final = r
					finishes++
					return nil
				},
			}
			_, err = WebSearchProbe(ctx, WebSearchConfig{Backend: "deepseek", DeepSeekBaseURL: server.URL, DeepSeekAPIKey: "fake", DeepSeekModel: "search", DeepSeekMeter: meter, DeepSeekObserver: &observer}, "fixture", 1)
			if (err != nil) != tc.wantError {
				t.Fatal(err)
			}
			if calls.Load() != 1 || finishes != 1 || start.ID == "" || final.ID != start.ID || start.SessionID != "session" || start.RunID != "child" || start.ParentRunID != "parent" || start.ParentToolUseID != "delegate" || start.ToolUseID != "search-tool" || start.AgentType != "worker" || start.TaskIndex != 2 || start.Backend != "deepseek" || start.Model != "search" || start.MaxOutputTokens != 1024 || !final.Dispatched || !final.ReservationCreated || final.Outcome != tc.outcome || final.UsageKnown != tc.known || final.Usage.OutputTokens != tc.output || final.MeterError || final.FinishedAt.Before(start.StartedAt) {
				t.Fatalf("unexpected start/final: %+v %+v", start, final)
			}
			if tc.httpStatus == 200 && (final.Usage.InputTokens != 12 || final.Usage.CacheReadTokens != 3 || final.Usage.CacheWriteTokens != 2) {
				t.Fatal(final.Usage)
			}
			totals, err := meter.Snapshot()
			if err != nil {
				t.Fatal(err)
			}
			u := totals["search"]
			if tc.known {
				if u.Attempts != 1 || u.Confirmed != 1 || u.InputTokens != 12 || u.OutputTokens != int64(tc.output) || u.Reserved != 0 {
					t.Fatal(u)
				}
			} else if u.Attempts != 1 || u.Confirmed != 0 || u.Reserved != 1124 || u.InputTokens != 0 || u.OutputTokens != 0 {
				t.Fatal(u)
			}
		})
	}
}

func TestModelSearchObservationWithoutMeterAndDenied(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		fmt.Fprint(w, observedSearchStart+observedSearchHit+observedSearchDelta(5)+observedSearchStop)
	}))
	defer server.Close()
	var finals []ModelSearchResult
	observer := ModelSearchObserver{OnFinish: func(_ context.Context, r ModelSearchResult) error { finals = append(finals, r); return nil }}
	cfg := WebSearchConfig{Backend: "deepseek", DeepSeekBaseURL: server.URL, DeepSeekAPIKey: "fake", DeepSeekModel: "search", DeepSeekObserver: &observer}
	if _, err := WebSearchProbe(t.Context(), cfg, "test", 1); err != nil {
		t.Fatal(err)
	}
	if len(finals) != 1 || !finals[0].Dispatched || finals[0].ReservationCreated || !finals[0].UsageKnown || finals[0].Usage.InputTokens != 12 || finals[0].Outcome != ModelSearchCompleted {
		t.Fatal(finals)
	}

	meter, err := llm.NewTokenMeter(map[string]llm.TokenLimit{"search": {Total: 1123, MaxInput: 100}})
	if err != nil {
		t.Fatal(err)
	}
	cfg.DeepSeekMeter = meter
	if _, err := WebSearchProbe(t.Context(), cfg, "test", 1); !errors.Is(err, llm.ErrTokenBudget) {
		t.Fatal(err)
	}
	if len(finals) != 2 || finals[1].Dispatched || finals[1].ReservationCreated || finals[1].UsageKnown || finals[1].Outcome != ModelSearchBudgetDenied || finals[1].ID == finals[0].ID || calls.Load() != 1 {
		t.Fatal(finals, calls.Load())
	}
	totals, err := meter.Snapshot()
	if err != nil || totals["search"].Attempts != 0 {
		t.Fatal(totals, err)
	}
}

func TestModelSearchObservationVetoAndRedirect(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if strings.HasSuffix(r.URL.Path, "/messages") {
			http.Redirect(w, r, "/other", 307)
			return
		}
		fmt.Fprint(w, observedSearchStart+observedSearchHit+observedSearchDelta(5)+observedSearchStop)
	}))
	defer server.Close()
	cfg := WebSearchConfig{Backend: "deepseek", DeepSeekBaseURL: server.URL, DeepSeekAPIKey: "fake", DeepSeekModel: "search"}
	cause := errors.New("private storage details")
	var finish ModelSearchResult
	cfg.DeepSeekObserver = &ModelSearchObserver{
		OnStart:  func(context.Context, ModelSearchAttempt) error { return cause },
		OnFinish: func(_ context.Context, r ModelSearchResult) error { finish = r; return nil },
	}
	if _, err := WebSearchProbe(t.Context(), cfg, "query", 1); !errors.Is(err, cause) || strings.Contains(err.Error(), cause.Error()) {
		t.Fatal(err)
	}
	if calls.Load() != 0 || finish.Dispatched || finish.Outcome != ModelSearchNotDispatched || finish.ID == "" {
		t.Fatal(calls.Load(), finish)
	}
	cfg.DeepSeekObserver.OnStart = nil
	if _, err := WebSearchProbe(t.Context(), cfg, "query", 1); err == nil {
		t.Fatal("observer unexpectedly followed redirect")
	}
	if calls.Load() != 1 || !finish.Dispatched || finish.Outcome != ModelSearchFailed {
		t.Fatal(calls.Load(), finish)
	}
	cfg.DeepSeekObserver = nil
	if _, err := WebSearchProbe(t.Context(), cfg, "query", 1); err != nil || calls.Load() != 3 {
		t.Fatal(err, calls.Load())
	}
}

func TestModelSearchObservationFinishErrorDoesNotDoubleCharge(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		fmt.Fprint(w, observedSearchStart+observedSearchHit+observedSearchDelta(5)+observedSearchStop)
	}))
	defer server.Close()
	meter, err := llm.NewTokenMeter(nil)
	if err != nil {
		t.Fatal(err)
	}
	cause := errors.New("host ledger persistence error")
	cfg := WebSearchConfig{Backend: "deepseek", DeepSeekBaseURL: server.URL, DeepSeekAPIKey: "fake", DeepSeekModel: "search", DeepSeekMeter: meter,
		DeepSeekObserver: &ModelSearchObserver{OnFinish: func(_ context.Context, r ModelSearchResult) error {
			if !r.UsageKnown {
				t.Error(r)
			}
			return cause
		}},
	}
	if _, err := WebSearchProbe(t.Context(), cfg, "query", 1); !errors.Is(err, cause) || strings.Contains(err.Error(), cause.Error()) {
		t.Fatal(err)
	}
	snapshot, err := meter.Snapshot()
	if err != nil || snapshot["search"].Attempts != 1 || snapshot["search"].Confirmed != 1 || snapshot["search"].InputTokens != 12 {
		t.Fatal(snapshot, err)
	}
}

func TestModelSearchObservationCancellationAndBoundBreach(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		fmt.Fprint(w, observedSearchStart+observedSearchHit+observedSearchDelta(1025)+observedSearchStop)
	}))
	defer server.Close()
	meter, err := llm.NewTokenMeter(map[string]llm.TokenLimit{"search": {Total: 1124, MaxInput: 100}})
	if err != nil {
		t.Fatal(err)
	}
	var finish ModelSearchResult
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	cfg := WebSearchConfig{Backend: "deepseek", DeepSeekBaseURL: server.URL, DeepSeekAPIKey: "fake", DeepSeekModel: "search", DeepSeekMeter: meter,
		DeepSeekObserver: &ModelSearchObserver{
			OnStart: func(context.Context, ModelSearchAttempt) error { cancel(); return nil },
			OnFinish: func(ctx context.Context, r ModelSearchResult) error {
				if ctx.Err() != nil {
					t.Errorf("final observer was canceled: %v", ctx.Err())
				}
				finish = r
				return nil
			},
		},
	}
	if _, err := WebSearchProbe(ctx, cfg, "query", 1); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if calls.Load() != 0 || finish.Dispatched || finish.ReservationCreated || finish.Outcome != ModelSearchNotDispatched {
		t.Fatal(calls.Load(), finish)
	}
	cfg.DeepSeekObserver.OnStart = nil
	if _, err := WebSearchProbe(t.Context(), cfg, "query", 1); !errors.Is(err, llm.ErrTokenBudget) {
		t.Fatal(err)
	}
	if calls.Load() != 1 || !finish.Dispatched || !finish.ReservationCreated || !finish.UsageKnown || !finish.MeterError || finish.Usage.OutputTokens != 1025 || finish.Outcome != ModelSearchFailed {
		t.Fatal(calls.Load(), finish)
	}
	snapshot, err := meter.Snapshot()
	if err != nil || !snapshot["search"].Breached || snapshot["search"].Confirmed != 1 || snapshot["search"].Reserved != 0 || snapshot["search"].OutputTokens != 1025 {
		t.Fatal(snapshot, err)
	}
}
