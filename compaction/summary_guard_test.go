package compaction

import (
	"context"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/transcript"
)

func TestSummaryGuard(t *testing.T) {
	for _, sync := range []bool{false, true} {
		for _, tc := range []struct{ raw, stop, want string }{
			{"<analysis>unfinished<summary>bad</summary>", "", ""}, {"partial", "max_tokens", ""}, {"partial", "length", ""}, {"partial", "incomplete", ""}, {"partial", "content_filter", ""},
			{"  ", "", ""}, {"<analysis>scratch</analysis>", "", ""}, {"<summary> </summary>", "", ""}, {"<analysis>partial", "", ""}, {"<summary>partial", "", ""}, {"<summary>…</summary>", "", ""},
			{"plain text", "", "plain text"}, {"<analysis>scratch</analysis><summary>ok</summary>", "end_turn", "Summary:\nok"},
		} {
			p := &captureProvider{reply: tc.raw, stop: tc.stop}
			got, err := ProviderSummarizer(p, 0, sync)(context.Background(), []llm.Message{llm.UserText("test")})
			if got != tc.want || (err != nil) != (tc.want == "") || p.calls != 1 {
				t.Fatalf("sync=%v case=%+v got=%q err=%v calls=%d", sync, tc, got, err, p.calls)
			}
		}
	}
	c := New(smallWindow(), (&recSummarizer{reply: "  "}).fn)
	msgs := []llm.Message{llm.UserText("one"), asstText("two"), llm.UserText("three")}
	if out, ok := c.Reactive(context.Background(), msgs); ok || !reflect.DeepEqual(out, msgs) || c.failures != 1 {
		t.Fatal("empty custom digest accepted")
	}
}

type summaryTransport func(*http.Request) (*http.Response, error)

func (f summaryTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestSummaryHTTPAttempts(t *testing.T) {
	for _, tc := range []struct {
		status, want int
		body         string
	}{
		{401, 1, "unauthorized"}, {503, 4, "unavailable"}, {413, 2, "too long"},
		{200, 1, "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"},
	} {
		calls := 0
		p, err := llm.NewProvider(llm.Config{Format: llm.FormatOpenAI, Model: "test", APIKey: "test", BaseURL: "https://offline.invalid", RetryInterval: time.Nanosecond, HTTPClient: &http.Client{Transport: summaryTransport(func(*http.Request) (*http.Response, error) {
			calls++
			return &http.Response{StatusCode: tc.status, Body: io.NopCloser(strings.NewReader(tc.body))}, nil
		})}})
		if err != nil {
			t.Fatal(err)
		}
		_, err = ProviderSummarizer(p, 0, false)(context.Background(), []llm.Message{llm.UserText("first"), asstText("second")})
		if err == nil || calls != tc.want {
			t.Fatalf("status %d: calls=%d err=%v", tc.status, calls, err)
		}
	}
}

// Only the input history comes from disk. Summary results are injected locally.
func TestArchivedSummaryBoundary(t *testing.T) {
	root := "../docs/sdk-samples-2026-12-16/_raw"
	if _, err := os.Stat(root); os.IsNotExist(err) {
		t.Skip("local samples unavailable")
	}
	files, err := filepath.Glob(filepath.Join(root, "*-tools", "transcripts", "*.jsonl"))
	if err != nil || len(files) < 4 {
		t.Fatalf("samples=%d err=%v", len(files), err)
	}
	for _, file := range files {
		recs, err := transcript.NewStore(filepath.Dir(file)).Load(file)
		if err != nil {
			t.Fatal(err)
		}
		msgs, _ := transcript.Messages(recs)
		for _, sync := range []bool{false, true} {
			p := &captureProvider{reply: "partial", stop: "max_tokens"}
			c := New(smallWindow(), ProviderSummarizer(p, 0, sync))
			out, ok := c.Reactive(context.Background(), msgs)
			if ok || p.calls != 1 || !reflect.DeepEqual(out, msgs) || !reflect.DeepEqual(llm.MessagesForAPI(out), llm.MessagesForAPI(msgs)) {
				t.Fatal("truncation changed history")
			}
			p.reply, p.stop = "digest", "end_turn"
			out, ok = c.Reactive(context.Background(), msgs)
			if !ok || boundaryCount(out) != boundaryCount(msgs)+1 || c.failures != 0 {
				t.Fatal("valid digest failed to recover")
			}
		}
	}
	t.Logf("%d histories, both modes", len(files))
}
