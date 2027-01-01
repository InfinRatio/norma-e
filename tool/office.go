package tool

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"path"
	"sort"
	"strconv"
	"strings"
)

// OfficeTextOptions bounds the OOXML extractor. Zero selects the default for
// that field. Limits apply to decompressed XML actually consumed (including
// workbook metadata) and UTF-8 bytes retained in the result. Extraction is
// structural, not a layout renderer: embedded media and charts are omitted.
type OfficeTextOptions struct {
	MaxPartBytes int64 // default 32 MiB
	MaxXMLBytes  int64 // default 64 MiB total
	MaxTextBytes int   // default 4 MiB, truncating only the returned text
}

// ExtractOfficeText extracts DOCX, XLSX or PPTX (kind with or without a leading
// dot) from untrusted bytes without writing files or resolving external
// relationships. Malformed XML and invalid references return errors even when
// the output text limit has been reached. Blank documents return empty text.
// Callers still own upload size, authorization, retention and storage policy.
func ExtractOfficeText(ctx context.Context, kind string, data []byte, opts OfficeTextOptions) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	zr, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return "", err
	}
	return extractOffice(ctx, zr, strings.ToLower(strings.TrimPrefix(kind, ".")), opts)
}

func (opts OfficeTextOptions) defaults() (OfficeTextOptions, error) {
	if opts.MaxPartBytes < 0 || opts.MaxXMLBytes < 0 || opts.MaxTextBytes < 0 {
		return opts, errors.New("negative Office extraction limit")
	}
	if opts.MaxPartBytes == 0 {
		opts.MaxPartBytes = 32 << 20
	}
	if opts.MaxXMLBytes == 0 {
		opts.MaxXMLBytes = 64 << 20
	}
	if opts.MaxTextBytes == 0 {
		opts.MaxTextBytes = 4 << 20
	}
	// The extraction reader uses an extra byte to detect overflow.
	if opts.MaxPartBytes == int64(^uint64(0)>>1) || opts.MaxXMLBytes == int64(^uint64(0)>>1) {
		return opts, errors.New("Office extraction limit too large")
	}
	return opts, nil
}

// sniffOffice recognises a family by its OOXML part prefixes. Non-Office ZIPs
// fall back to the ordinary binary placeholder in the Read tool.
func sniffOffice(zr *zip.Reader) (kind string, ok bool) {
	var word, xl, ppt bool
	for _, f := range zr.File {
		switch {
		case strings.HasPrefix(f.Name, "word/"):
			word = true
		case strings.HasPrefix(f.Name, "xl/"):
			xl = true
		case strings.HasPrefix(f.Name, "ppt/"):
			ppt = true
		}
	}
	switch {
	case word:
		return "docx", true
	case xl:
		return "xlsx", true
	case ppt:
		return "pptx", true
	}
	return "", false
}

// officeReader enforces per-part and total decompression bounds and rejects
// ambiguous duplicate part names. All relationship targets remain inside the
// in-memory ZIP. It never writes to the filesystem.
type officeReader struct {
	ctx       context.Context
	parts     map[string]*zip.File
	duplicate map[string]bool
	remaining int64
	maxPart   int64
}

func (r *officeReader) readPart(name string) ([]byte, error) {
	if err := r.ctx.Err(); err != nil {
		return nil, err
	}
	f := r.parts[name]
	if f == nil {
		return nil, fmt.Errorf("missing Office part %q", name)
	}
	if r.duplicate[name] {
		return nil, fmt.Errorf("duplicate Office part %q", name)
	}
	limit := min(r.maxPart, r.remaining)
	if f.UncompressedSize64 > uint64(limit) {
		return nil, fmt.Errorf("Office XML limit exceeded by %q", name)
	}
	input, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer input.Close()
	data, err := io.ReadAll(io.LimitReader(contextReader{r.ctx, input}, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("Office XML limit exceeded by %q", name)
	}
	r.remaining -= int64(len(data))
	return data, nil
}

type contextReader struct {
	ctx context.Context
	r   io.Reader
}

func (r contextReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.r.Read(p)
}

// officeText stores only a bounded prefix. Continuing to validate parts after
// the bound is reached avoids silently accepting corrupted tail XML or ZIP data.
type officeText struct {
	b       strings.Builder
	max     int
	hasText bool
}

func (t *officeText) add(s string) {
	t.b.WriteString(s[:min(len(s), t.max-t.b.Len())])
}

func (t *officeText) content(s string) {
	if strings.TrimSpace(s) != "" {
		t.hasText = true
	}
	t.add(s)
}

func (t *officeText) tabs(n int) {
	t.add(strings.Repeat("\t", min(n, t.max-t.b.Len())))
}

func (t *officeText) String() string {
	return strings.TrimSpace(strings.ToValidUTF8(t.b.String(), ""))
}

func extractOffice(ctx context.Context, zr *zip.Reader, kind string, opts OfficeTextOptions) (string, error) {
	opts, err := opts.defaults()
	if err != nil {
		return "", err
	}
	reader := &officeReader{
		ctx: ctx, parts: make(map[string]*zip.File), duplicate: make(map[string]bool),
		remaining: opts.MaxXMLBytes, maxPart: opts.MaxPartBytes,
	}
	for _, f := range zr.File {
		if reader.parts[f.Name] != nil {
			reader.duplicate[f.Name] = true
		}
		reader.parts[f.Name] = f
	}
	out := &officeText{max: opts.MaxTextBytes}
	switch kind {
	case "docx":
		err = paragraphPart(reader, "word/document.xml", out)
	case "pptx":
		err = extractPptx(reader, out)
	case "xlsx":
		err = extractXlsx(reader, out)
	default:
		err = fmt.Errorf("unknown Office document family %q", kind)
	}
	if err != nil {
		return "", err
	}
	if !out.hasText {
		return "", ctx.Err()
	}
	return out.String(), ctx.Err()
}

// walkXML uses strict tokenization and checks context during parsing. Reject
// missing or multiple root elements and text outside the XML document.
func walkXML(ctx context.Context, data []byte, visit func(xml.Token) error) error {
	dec := xml.NewDecoder(contextReader{ctx, bytes.NewReader(data)})
	depth, roots := 0, 0
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		tok, err := dec.Token()
		if errors.Is(err, io.EOF) {
			if depth != 0 || roots != 1 {
				return errors.New("invalid Office XML document")
			}
			return nil
		}
		if err != nil {
			return err
		}
		switch t := tok.(type) {
		case xml.StartElement:
			if depth == 0 {
				roots++
			}
			depth++
			if depth > 512 {
				return errors.New("Office XML nesting limit exceeded")
			}
		case xml.EndElement:
			depth--
		case xml.CharData:
			if depth == 0 && len(bytes.TrimSpace(t)) != 0 {
				return errors.New("text outside Office XML root")
			}
		}
		if err := visit(tok); err != nil {
			return err
		}
	}
}

// paragraphPart preserves paragraph boundaries and run text for both the
// wordprocessing and drawing namespaces.
func paragraphPart(r *officeReader, name string, out *officeText) error {
	data, err := r.readPart(name)
	if err != nil {
		return err
	}
	inText := 0
	return walkXML(r.ctx, data, func(token xml.Token) error {
		switch t := token.(type) {
		case xml.StartElement:
			switch t.Name.Local {
			case "t":
				inText++
			case "tab":
				out.add("\t")
			case "br":
				out.add("\n")
			}
		case xml.EndElement:
			switch t.Name.Local {
			case "t":
				inText--
			case "p":
				out.add("\n")
			}
		case xml.CharData:
			if inText > 0 {
				out.content(string(t))
			}
		}
		return nil
	})
}

type numberedPart struct {
	n    int
	name string
}

func numberedParts(r *officeReader, prefix string) []numberedPart {
	var out []numberedPart
	for name := range r.parts {
		base, ok := strings.CutPrefix(name, prefix)
		if !ok || !strings.HasSuffix(base, ".xml") {
			continue
		}
		if n, err := strconv.Atoi(strings.TrimSuffix(base, ".xml")); err == nil && n > 0 {
			out = append(out, numberedPart{n, name})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].n == out[j].n {
			return out[i].name < out[j].name
		}
		return out[i].n < out[j].n
	})
	return out
}

func extractPptx(r *officeReader, out *officeText) error {
	slides := numberedParts(r, "ppt/slides/slide")
	if len(slides) == 0 {
		return errors.New("no slides found under ppt/slides/")
	}
	for _, s := range slides {
		out.add(fmt.Sprintf("\n## Slide %d\n", s.n))
		if err := paragraphPart(r, s.name, out); err != nil {
			return err
		}
	}
	return nil
}

type xlsxSheet struct {
	name string
	path string
}

func extractXlsx(r *officeReader, out *officeText) error {
	var shared []string
	if r.parts["xl/sharedStrings.xml"] != nil {
		data, err := r.readPart("xl/sharedStrings.xml")
		if err != nil {
			return err
		}
		var b strings.Builder
		inSI, inText := false, false
		err = walkXML(r.ctx, data, func(token xml.Token) error {
			switch t := token.(type) {
			case xml.StartElement:
				if t.Name.Local == "si" {
					b.Reset()
					inSI = true
				} else if t.Name.Local == "t" {
					inText = true
				}
			case xml.EndElement:
				if t.Name.Local == "si" {
					shared = append(shared, b.String())
					inSI = false
				} else if t.Name.Local == "t" {
					inText = false
				}
			case xml.CharData:
				if inSI && inText {
					b.Write(t)
				}
			}
			return nil
		})
		if err != nil {
			return err
		}
	}

	sheets, err := workbookSheets(r)
	if err != nil {
		return err
	}
	for _, sh := range sheets {
		data, err := r.readPart(sh.path)
		if err != nil {
			return err
		}
		out.add("\n## ")
		out.add(sh.name)
		out.add("\n")
		if err := writeSheetCells(r.ctx, out, data, shared); err != nil {
			return err
		}
	}
	return nil
}

func workbookSheets(r *officeReader) ([]xlsxSheet, error) {
	// Some producer-generated extracts omit both workbook metadata files.
	// Retain the safe numeric worksheet fallback used by indexing hosts.
	if r.parts["xl/workbook.xml"] == nil && r.parts["xl/_rels/workbook.xml.rels"] == nil {
		var sheets []xlsxSheet
		for _, part := range numberedParts(r, "xl/worksheets/sheet") {
			sheets = append(sheets, xlsxSheet{fmt.Sprintf("Sheet %d", part.n), part.name})
		}
		if len(sheets) == 0 {
			return nil, errors.New("no worksheets found")
		}
		return sheets, nil
	}
	data, err := r.readPart("xl/_rels/workbook.xml.rels")
	if err != nil {
		return nil, err
	}
	rels := map[string]string{}
	err = walkXML(r.ctx, data, func(token xml.Token) error {
		se, ok := token.(xml.StartElement)
		if !ok || se.Name.Local != "Relationship" {
			return nil
		}
		var id, target, mode string
		for _, attr := range se.Attr {
			switch attr.Name.Local {
			case "Id":
				id = attr.Value
			case "Target":
				target = attr.Value
			case "TargetMode":
				mode = attr.Value
			}
		}
		if mode != "" && mode != "Internal" {
			return nil
		}
		// Relative targets are relative to xl/workbook.xml; absolute
		// package paths are relative to the ZIP root, never the host.
		if strings.HasPrefix(target, "/") {
			target = path.Clean(strings.TrimPrefix(target, "/"))
		} else {
			target = path.Clean(path.Join("xl", target))
		}
		if id != "" && strings.HasPrefix(target, "xl/worksheets/") && strings.HasSuffix(target, ".xml") {
			if _, duplicate := rels[id]; duplicate {
				return errors.New("duplicate worksheet relationship id")
			}
			rels[id] = target
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	data, err = r.readPart("xl/workbook.xml")
	if err != nil {
		return nil, err
	}
	var out []xlsxSheet
	err = walkXML(r.ctx, data, func(token xml.Token) error {
		se, ok := token.(xml.StartElement)
		if !ok || se.Name.Local != "sheet" {
			return nil
		}
		var name, id string
		for _, attr := range se.Attr {
			switch attr.Name.Local {
			case "name":
				name = attr.Value
			case "id":
				id = attr.Value
			}
		}
		target := rels[id]
		if target == "" {
			return fmt.Errorf("unresolved worksheet relationship %q", id)
		}
		out = append(out, xlsxSheet{name, target})
		return nil
	})
	if err != nil {
		return nil, err
	}
	if len(out) == 0 {
		return nil, errors.New("no sheets found in xl/workbook.xml")
	}
	return out, nil
}

// writeSheetCells preserves gap columns and resolves shared string references.
// It writes bounded text incrementally rather than building arbitrarily large
// gap arrays or repeated copies of shared strings.
func writeSheetCells(ctx context.Context, out *officeText, data []byte, shared []string) error {
	lastCol, cellCol := -1, -1
	cellType := ""
	var cellVal strings.Builder
	inValue := false
	return walkXML(ctx, data, func(token xml.Token) error {
		switch t := token.(type) {
		case xml.StartElement:
			switch t.Name.Local {
			case "row":
				lastCol = -1
			case "c":
				cellVal.Reset()
				cellType, cellCol = "", -1
				for _, a := range t.Attr {
					switch a.Name.Local {
					case "t":
						cellType = a.Value
					case "r":
						var err error
						cellCol, err = colIndex(a.Value)
						if err != nil {
							return err
						}
					}
				}
			case "v", "t":
				inValue = true
			}
		case xml.EndElement:
			switch t.Name.Local {
			case "v", "t":
				inValue = false
			case "c":
				val := cellVal.String()
				if cellType == "s" {
					index, err := strconv.Atoi(val)
					if err != nil || index < 0 || index >= len(shared) {
						return errors.New("invalid Office shared string index")
					}
					val = shared[index]
				}
				if cellCol < 0 {
					cellCol = lastCol + 1
				}
				if cellCol <= lastCol || cellCol >= 16384 {
					return errors.New("invalid Office worksheet column")
				}
				if lastCol < 0 {
					out.tabs(cellCol)
				} else {
					out.tabs(cellCol - lastCol)
				}
				out.content(val)
				lastCol = cellCol
			case "row":
				out.add("\n")
			}
		case xml.CharData:
			if inValue {
				cellVal.Write(t)
			}
		}
		return nil
	})
}

// Excel limits a sheet to 16,384 columns (XFD). Check before any padding.
func colIndex(ref string) (int, error) {
	n, count := 0, 0
	for _, ch := range ref {
		if ch < 'A' || ch > 'Z' {
			break
		}
		n = n*26 + int(ch-'A') + 1
		count++
		if n > 16384 {
			return -1, errors.New("Office column index exceeds XFD")
		}
	}
	if n == 0 {
		return -1, errors.New("invalid Office cell reference")
	}
	row, err := strconv.Atoi(ref[count:])
	if err != nil || row <= 0 || row > 1048576 {
		return -1, errors.New("invalid Office cell row")
	}
	return n - 1, nil
}
