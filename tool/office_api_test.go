package tool

import (
	"archive/zip"
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"
	"unicode/utf8"
)

func officeBytes(t *testing.T, parts map[string]string) []byte {
	t.Helper()
	var b bytes.Buffer
	w := zip.NewWriter(&b)
	for name, payload := range parts {
		part, err := w.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write([]byte(payload)); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func TestExtractOfficeTextBoundsAndValidation(t *testing.T) {
	doc := func(body string) []byte {
		return officeBytes(t, map[string]string{"word/document.xml": body})
	}
	ctx := context.Background()
	body := doc("<document><p><t>abcdefghi世界</t></p></document>")
	text, err := ExtractOfficeText(ctx, ".docx", body, OfficeTextOptions{MaxTextBytes: 10})
	if err != nil || text != "abcdefghi" || !utf8.ValidString(text) {
		t.Fatalf("bounded UTF-8 output = %q, %v", text, err)
	}
	if _, err := ExtractOfficeText(ctx, "docx", body, OfficeTextOptions{MaxXMLBytes: 5}); err == nil {
		t.Fatal("expected decompressed XML limit error")
	}
	if _, err := ExtractOfficeText(ctx, "docx", body, OfficeTextOptions{MaxPartBytes: 5}); err == nil {
		t.Fatal("expected per-part limit error")
	}
	invalid := doc("<document><p><t>many characters</t></p><bad></document>")
	if _, err := ExtractOfficeText(ctx, "docx", invalid, OfficeTextOptions{MaxTextBytes: 5}); err == nil {
		t.Fatal("malformed XML tail must not be hidden by text truncation")
	}
	invalid = doc("<document></document><extra/>")
	if _, err := ExtractOfficeText(ctx, "docx", invalid, OfficeTextOptions{}); err == nil {
		t.Fatal("multiple XML roots accepted")
	}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := ExtractOfficeText(canceled, "docx", body, OfficeTextOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancellation lost: %v", err)
	}
}

func TestExtractOfficeTextWorkbookOrderAndMalformedReferences(t *testing.T) {
	ctx := context.Background()
	files := map[string]string{
		"xl/workbook.xml":            `<workbook xmlns:r="urn:rel"><sheets><sheet name="Second" r:id="r2"/><sheet name="First" r:id="r1"/></sheets></workbook>`,
		"xl/_rels/workbook.xml.rels": `<Relationships><Relationship Id="r1" Target="worksheets/sheet1.xml"/><Relationship Id="r2" Target="/xl/worksheets/sheet2.xml"/></Relationships>`,
		"xl/worksheets/sheet1.xml":   `<worksheet><row><c r="A1"><v>one</v></c></row></worksheet>`,
		"xl/worksheets/sheet2.xml":   `<worksheet><row><c r="A1" t="s"><v>0</v></c><c r="C1"><v>two</v></c></row></worksheet>`,
		"xl/sharedStrings.xml":       `<sst><si><r><t>alpha</t></r><r><t>beta</t></r></si></sst>`,
	}
	text, err := ExtractOfficeText(ctx, "xlsx", officeBytes(t, files), OfficeTextOptions{})
	if err != nil || strings.Index(text, "## Second") > strings.Index(text, "## First") || !strings.Contains(text, "alphabeta\t\ttwo") {
		t.Fatalf("workbook order/columns: %q, %v", text, err)
	}
	files["xl/worksheets/sheet2.xml"] = `<worksheet><row><c r="A1" t="s"><v>1</v></c></row></worksheet>`
	if _, err := ExtractOfficeText(ctx, "xlsx", officeBytes(t, files), OfficeTextOptions{}); err == nil {
		t.Fatal("missing shared string reference accepted")
	}
	files["xl/worksheets/sheet2.xml"] = `<worksheet><row><c r="ZZZZ999"><v>bad reference</v></c></row></worksheet>`
	if _, err := ExtractOfficeText(ctx, "xlsx", officeBytes(t, files), OfficeTextOptions{}); err == nil {
		t.Fatal("unbounded column accepted")
	}
	files["xl/_rels/workbook.xml.rels"] = `<Relationships><Relationship Id="r1" Target="worksheets/sheet1.xml"/><Relationship Id="r2" TargetMode="External" Target="https://example.com/sheet.xml"/></Relationships>`
	if _, err := ExtractOfficeText(ctx, "xlsx", officeBytes(t, files), OfficeTextOptions{}); err == nil {
		t.Fatal("external worksheet/direct reference accepted")
	}
}

func TestExtractOfficeTextBlankAndTotalLimit(t *testing.T) {
	blank := officeBytes(t, map[string]string{"ppt/slides/slide1.xml": "<sld><p><t> </t></p></sld>"})
	text, err := ExtractOfficeText(context.Background(), "pptx", blank, OfficeTextOptions{})
	if err != nil || text != "" {
		t.Fatalf("blank slides projected as text: %q, %v", text, err)
	}
	part := "<sld><p><t>hello</t></p></sld>"
	body := officeBytes(t, map[string]string{"ppt/slides/slide1.xml": part, "ppt/slides/slide2.xml": part})
	if _, err := ExtractOfficeText(context.Background(), "pptx", body, OfficeTextOptions{MaxXMLBytes: int64(len(part)*2 - 1)}); err == nil {
		t.Fatal("aggregate XML limit accepted")
	}
}
