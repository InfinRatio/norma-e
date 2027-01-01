// Package mcp integrates Model Context Protocol tools (FR-10). It uses
// the official Go MCP SDK to connect to external servers over a host-selected
// transport and also supports in-process tools (Go functions). Every MCP tool is
// adapted to a tool.CoreTool named mcp__<server>__<tool> (FR-10.2/10.3).
package mcp

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/InfinRatio/norma-e/llm"
	"github.com/InfinRatio/norma-e/permission"
	"github.com/InfinRatio/norma-e/tool"
	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// ToolName builds the three-segment MCP tool name.
func ToolName(server, name string) string { return "mcp__" + server + "__" + name }

// --- in-process server ---

// InProcessTool is a Go-native tool exposed under the MCP naming convention.
type InProcessTool struct {
	Name        string
	Description string
	Schema      map[string]any
	Handler     func(ctx context.Context, args json.RawMessage) (string, error)
}

// InProcessServer adapts a set of in-process tools to CoreTools (FR-10.3).
func InProcessServer(server string, tools []InProcessTool) []tool.CoreTool {
	out := make([]tool.CoreTool, 0, len(tools))
	for _, it := range tools {
		it := it
		out = append(out, tool.Build(tool.Spec{
			Name:        ToolName(server, it.Name),
			Description: it.Description,
			Schema:      it.Schema,
			Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
				return permission.AskUser("call MCP tool " + ToolName(server, it.Name) + "?")
			},
			Run: func(ctx context.Context, in json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
				text, err := it.Handler(ctx, in)
				if err != nil {
					return tool.Errorf("Error: " + err.Error()), nil
				}
				return tool.CapResult(tc, tool.Text(text)), nil
			},
		}))
	}
	return out
}

// Client is a connection to one MCP server backed by the official Go SDK.
// The client only consumes explicitly discovered tools; no sampling,
// elicitation or other server-initiated authority is granted here.
type Client struct {
	server  string
	session *sdk.ClientSession
	closer  io.Closer // optional caller-owned stream cleanup
}

// NewClientWithTransport accepts an explicitly configured official SDK
// transport. Hosts own endpoint validation, credential handling, process
// policy and authorization. For HTTP configure a StreamableClientTransport
// with an appropriately restricted HTTP client.
func NewClientWithTransport(ctx context.Context, server string, transport sdk.Transport) (*Client, error) {
	if transport == nil {
		return nil, fmt.Errorf("MCP transport is required")
	}
	c := sdk.NewClient(&sdk.Implementation{Name: "norma", Version: "0.11"}, nil)
	session, err := c.Connect(ctx, transport, nil)
	if err != nil {
		return nil, err
	}
	return &Client{server: server, session: session}, nil
}

// DiscoverTools fetches a complete bounded inventory using an existing
// host-authorized official SDK session. The limit prevents a malicious server
// from forcing unbounded pagination or duplicate tool definitions.
func DiscoverTools(ctx context.Context, session *sdk.ClientSession) ([]*sdk.Tool, error) {
	const maxTools, maxPages = 1024, 128
	var out []*sdk.Tool
	seenCursors := map[string]bool{}
	seenNames := map[string]bool{}
	cursor := ""
	for range maxPages {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if seenCursors[cursor] {
			return nil, fmt.Errorf("MCP tool listing repeated a pagination cursor")
		}
		seenCursors[cursor] = true
		page, err := session.ListTools(ctx, &sdk.ListToolsParams{Cursor: cursor})
		if err != nil {
			return nil, err
		}
		if page == nil {
			return nil, fmt.Errorf("MCP returned an empty tool listing")
		}
		for _, rt := range page.Tools {
			if rt == nil || rt.Name == "" || seenNames[rt.Name] {
				return nil, fmt.Errorf("MCP returned an invalid or duplicate tool")
			}
			seenNames[rt.Name] = true
			out = append(out, rt)
			if len(out) > maxTools {
				return nil, fmt.Errorf("MCP tool listing exceeds %d tools", maxTools)
			}
		}
		if page.NextCursor == "" {
			return out, nil
		}
		cursor = page.NextCursor
	}
	return nil, fmt.Errorf("MCP tool listing exceeds %d pages", maxPages)
}

// Tools discovers the bounded inventory and adapts each tool to the existing
// Norma CoreTool interface and approval policy.
func (c *Client) Tools(ctx context.Context) ([]tool.CoreTool, error) {
	list, err := DiscoverTools(ctx, c.session)
	if err != nil {
		return nil, err
	}
	out := make([]tool.CoreTool, 0, len(list))
	for _, rt := range list {
		core, err := c.wrap(rt)
		if err != nil {
			return nil, err
		}
		out = append(out, core)
	}
	return out, nil
}

func (c *Client) wrap(rt *sdk.Tool) (tool.CoreTool, error) {
	schema := map[string]any{"type": "object"}
	if rt.InputSchema != nil {
		data, err := json.Marshal(rt.InputSchema)
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(data, &schema); err != nil {
			return nil, fmt.Errorf("invalid MCP tool schema: %w", err)
		}
	}
	full := ToolName(c.server, rt.Name)
	return tool.Build(tool.Spec{
		Name:        full,
		Description: rt.Description,
		Schema:      schema,
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.AskUser("call MCP tool " + full + "?")
		},
		Run: func(ctx context.Context, in json.RawMessage, tc *tool.ToolContext) (tool.Result, error) {
			args := json.RawMessage("{}")
			if len(in) > 0 {
				var object map[string]json.RawMessage
				if err := json.Unmarshal(in, &object); err != nil || object == nil {
					return tool.Errorf("Error: MCP tool arguments must be a JSON object"), nil
				}
				args = in
			}
			res, err := c.session.CallTool(ctx, &sdk.CallToolParams{Name: rt.Name, Arguments: args})
			if err != nil {
				return tool.Errorf("Error: " + err.Error()), nil
			}
			return tool.CapResult(tc, ConvertResult(res)), nil
		},
	}), nil
}

// ConvertResult preserves text and image blocks in their original order.
// Other typed content is represented by a short notice rather than blindly
// inserting binary data into the model context. No resource is downloaded and
// no server-requested input is fulfilled implicitly. Text-only hosts may use
// TextResult instead to retain the protocol's JSON representation.
func ConvertResult(res *sdk.CallToolResult) tool.Result {
	if res == nil {
		return tool.Errorf("Error: empty MCP result")
	}
	if len(res.InputRequests) > 0 || res.RequestState != "" {
		return tool.Errorf("Error: MCP server requested additional input; host approval required")
	}
	var content []mcpContentBlock
	for _, block := range res.Content {
		switch v := block.(type) {
		case *sdk.TextContent:
			content = append(content, mcpContentBlock{Type: "text", Text: v.Text})
		case *sdk.ImageContent:
			content = append(content, mcpContentBlock{Type: "image", MimeType: v.MIMEType, Data: base64.StdEncoding.EncodeToString(v.Data)})
		case *sdk.AudioContent:
			content = append(content, mcpContentBlock{Type: "audio"})
		default:
			content = append(content, mcpContentBlock{Type: "resource"})
		}
	}
	if len(content) == 0 && res.StructuredContent != nil {
		data, err := json.Marshal(res.StructuredContent)
		if err == nil {
			content = append(content, mcpContentBlock{Type: "text", Text: string(data)})
		}
	}
	return mcpContentToResult(content, res.IsError)
}

// TextResult is the compatibility projection for hosts that persist a
// text-only tool result. It leaves unsupported typed blocks as JSON and
// falls back to structured content. Native-media callers should instead use
// ConvertResult.
func TextResult(res *sdk.CallToolResult) string {
	if res == nil {
		return ""
	}
	var parts []string
	for _, block := range res.Content {
		if v, ok := block.(*sdk.TextContent); ok {
			parts = append(parts, v.Text)
		} else if data, err := json.Marshal(block); err == nil {
			parts = append(parts, string(data))
		}
	}
	if len(parts) == 0 && res.StructuredContent != nil {
		if data, err := json.Marshal(res.StructuredContent); err == nil {
			parts = append(parts, string(data))
		}
	}
	return strings.Join(parts, "\n")
}

// mcpContentBlock is one entry of an MCP tools/call response content array.
type mcpContentBlock struct {
	Type     string `json:"type"`
	Text     string `json:"text"`
	MimeType string `json:"mimeType"`
	Data     string `json:"data"`
}

// mcpContentToResult converts an MCP response's content array into a tool
// Result: text accumulates, image blocks pass through as native image blocks
// at their original position, and any other typed content (audio, resource
// links, …) degrades to a short notice rather than vanishing silently.
func mcpContentToResult(content []mcpContentBlock, isError bool) tool.Result {
	var blocks []llm.ContentBlock
	var text strings.Builder
	for _, blk := range content {
		switch blk.Type {
		case "text":
			text.WriteString(blk.Text)
		case "image":
			if text.Len() > 0 {
				blocks = append(blocks, llm.TextBlock(text.String()))
				text.Reset()
			}
			blocks = append(blocks, llm.ImageBlock(blk.MimeType, blk.Data))
		default:
			text.WriteString(fmt.Sprintf("\n[%s content omitted from tool result]", blk.Type))
		}
	}
	if text.Len() > 0 || len(blocks) == 0 {
		blocks = append(blocks, llm.TextBlock(text.String()))
	}
	out := tool.Result{Content: blocks}
	out.IsError = isError
	return out
}

// Close shuts down the client's session and any caller-supplied streams.
func (c *Client) Close() error {
	err := c.session.Close()
	if c.closer != nil {
		if closeErr := c.closer.Close(); err == nil {
			err = closeErr
		}
	}
	return err
}
