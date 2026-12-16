package llm

import "testing"

func TestResponsesIncompleteReason(t *testing.T) {
	for _, tc := range []struct{ raw, want string }{
		{`{"status":"incomplete"}`, "incomplete"},
		{`{"status":"incomplete","incomplete_details":{"reason":"content_filter"}}`, "incomplete"},
		{`{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}`, "max_tokens"},
	} {
		_, stop, _, err := parseResponsesResponse([]byte(tc.raw))
		ev, ok, serr := parseResponsesFrame("response.incomplete", `{"response":`+tc.raw+"}")
		if err != nil || serr != nil || !ok || ev.StopReason != tc.want || stop != tc.want {
			t.Fatalf("complete=%q stream=%q errors=%v,%v", stop, ev.StopReason, err, serr)
		}
	}
}
