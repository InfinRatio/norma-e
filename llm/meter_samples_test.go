package llm_test

import (
	"bufio"
	"encoding/csv"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/InfinRatio/norma-e/llm"
)

// Replay only recorded counters. Do not execute archived code, open sample
// writers or use the offline copies of earlier conversations.
func TestMeterArchivedAttempts(t *testing.T) {
	root := filepath.Join("..", "docs", "sdk-samples-2026-12-16", "_raw")
	if _, err := os.Stat(root); os.IsNotExist(err) {
		t.Skip("local samples unavailable")
	}
	f, err := os.Open(filepath.Join(root, "all-metrics.csv"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) < 2 || len(rows[0]) < 4 {
		t.Fatal("missing sample index")
	}
	// The final interrupted phase was not included in all-metrics.csv.
	rows = append(rows[1:], []string{"limited", "1-anthropic", "noa", "kimi-k3.1-pro"})
	limits := map[string]llm.TokenLimit{}
	const maxInput, maxOut = 150000, 32768
	for _, row := range rows {
		limits[row[3]] = llm.TokenLimit{Total: 100000000, MaxInput: maxInput}
	}
	m, err := llm.NewTokenMeter(limits)
	if err != nil {
		t.Fatal(err)
	}
	lines := func(path string, fn func([]byte)) int {
		t.Helper()
		fp, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer fp.Close()
		sc := bufio.NewScanner(fp)
		n := 0
		for sc.Scan() {
			fn(sc.Bytes())
			n++
		}
		if err = sc.Err(); err != nil {
			t.Fatal(err)
		}
		return n
	}
	for _, row := range rows {
		dir := filepath.Join(root, row[0], row[1]+"-"+row[2])
		reserve := func() *llm.TokenAttempt {
			a, err := m.Reserve(row[3], maxOut)
			if err != nil {
				t.Fatal(err)
			}
			return a
		}
		sent := lines(filepath.Join(dir, "wire.jsonl"), func([]byte) {})
		recorded := lines(filepath.Join(dir, "requests.jsonl"), func(b []byte) {
			var req []json.RawMessage
			if json.Unmarshal(b, &req) != nil || len(req) < 7 {
				t.Fatal("unexpected usage record")
			}
			var u llm.Usage
			var failure string
			if json.Unmarshal(req[2], &u) != nil || json.Unmarshal(req[6], &failure) != nil {
				t.Fatal("bad usage")
			}
			a := reserve()
			if failure == "" {
				if err := a.Confirm(u); err != nil {
					t.Fatal(err)
				}
			}
		})
		if sent < recorded {
			t.Fatal("missing send log")
		}
		for range sent - recorded {
			reserve()
		}
	}
	all, err := m.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	var total llm.TokenUsage
	for model, u := range all {
		total.Attempts += u.Attempts
		total.Confirmed += u.Confirmed
		total.InputTokens += u.InputTokens
		total.OutputTokens += u.OutputTokens
		total.CacheReadTokens += u.CacheReadTokens
		total.CacheWriteTokens += u.CacheWriteTokens
		total.Reserved += u.Reserved
		if u.Breached || u.InputTokens+u.OutputTokens+u.Reserved > 100000000 {
			t.Fatal("over budget")
		}
		// Probe remaining capacity on this exact history without making a call.
		// Reserving one token above the limit must leave the ledger untouched.
		left := limits[model].Total - u.InputTokens - u.OutputTokens - u.Reserved
		if left <= maxInput {
			t.Fatal("unexpected sample capacity")
		}
		if _, err := m.Reserve(model, int(left-maxInput+1)); !errors.Is(err, llm.ErrTokenBudget) {
			t.Fatal("over-limit probe was accepted")
		}
		if _, err := m.Reserve(model, int(left-maxInput)); err != nil {
			t.Fatal(err)
		}
		if _, err := m.Reserve(model, 1); !errors.Is(err, llm.ErrTokenBudget) {
			t.Fatal("exhausted model accepted another request")
		}
	}
	want := llm.TokenUsage{Attempts: 4327, Confirmed: 4228, InputTokens: 88564092, OutputTokens: 1070576, CacheReadTokens: 62056688, CacheWriteTokens: 2292, Reserved: 99 * (maxInput + maxOut)}
	if len(all) != 5 || total != want {
		t.Fatalf("models=%d totals=%+v want %+v", len(all), total, want)
	}
	t.Logf("models=%d totals=%+v", len(all), total)
}
