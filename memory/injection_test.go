package memory

import (
	"strings"
	"testing"
	"time"

	"github.com/InfinRatio/norma-e/llm"
)

func TestInjectByteLimit(t *testing.T) {
	now := time.Now()
	mems := []Memory{{Name: "big", Content: strings.Repeat("长", 80)}, {Name: "small", Content: "小"}}
	want := "q\n\n" + RenderForInjection(mems, now)
	for _, n := range []int{0, len(want) - 1} {
		if got := Inject("q", mems, now, n, false); got.Text() != want || len(got.Content) != 1 {
			t.Fatal("default or exact limit changed rendering")
		}
	}
	small := "\n\n" + RenderForInjection(mems[1:], now)
	for _, sep := range []bool{false, true} {
		if got := Inject("q", mems, now, len(small), sep); got.Text() != "q"+small {
			t.Fatal("did not skip oversized entry")
		}
		if got := Inject("q", mems, now, len(small)-1, sep); got.Text() != "q" {
			t.Fatal("partial entry")
		}
	}
}

func TestInjectionView(t *testing.T) {
	now := time.Now()
	a := Memory{Name: "a", Content: "unique-A", ModTime: now}
	b := Memory{Name: "b", Content: "unique-B", ModTime: now}
	first := Inject("prompt", []Memory{a}, now, 0, true)
	next := Inject("next", []Memory{a, b}, now, 0, true)
	next.Content = append(next.Content, llm.TextBlock("hook"))
	updated := a
	updated.Content = "update"
	msgs := []llm.Message{first, next, Inject("change", []Memory{updated}, now, 0, true), first, Inject("later", []Memory{a}, now.Add(72*time.Hour), 0, true)}
	out := DeduplicateInjections(msgs)
	if strings.Contains(out[1].Text(), a.Content) || !strings.Contains(out[1].Text(), b.Content) || !strings.HasSuffix(out[1].Text(), "hook") || !strings.Contains(msgs[1].Text(), a.Content) {
		t.Fatal("projection or retention")
	}
	if !strings.Contains(out[2].Text(), "update") || !strings.Contains(out[3].Text(), a.Content) || !strings.Contains(out[4].Text(), "point-in-time") {
		t.Fatal("version or age lost")
	}
	view := llm.MessagesForAPI([]llm.Message{first, llm.BoundaryMessage(llm.BoundaryMeta{}), next})
	if !strings.Contains(DeduplicateInjections(view)[0].Text(), a.Content) {
		t.Fatal("referenced hidden memory")
	}
}
