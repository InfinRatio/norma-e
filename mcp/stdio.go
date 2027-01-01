package mcp

import (
	"context"
	"io"
	"os"
	"os/exec"
	"time"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

// NewStdioClient spawns an MCP server as a subprocess using the official MCP
// stdio transport. Call Close to terminate it. env is applied on top of the
// parent environment for local CLI compatibility; multi-user hosts should
// provide an explicitly scoped exec.Cmd via NewClientWithTransport.
func NewStdioClient(ctx context.Context, server, command string, env map[string]string, args ...string) (*Client, error) {
	cmd := exec.Command(command, args...)
	if len(env) > 0 {
		cmd.Env = os.Environ()
		for k, v := range env {
			cmd.Env = append(cmd.Env, k+"="+v)
		}
	}
	return NewClientWithTransport(ctx, server, &sdk.CommandTransport{
		Command: cmd, TerminateDuration: time.Second,
	})
}

// newClientWithConn builds a Client over arbitrary streams (used by tests).
func newClientWithConn(ctx context.Context, server string, r io.Reader, w io.Writer, closer io.Closer) (*Client, error) {
	reader, ok := r.(io.ReadCloser)
	if !ok {
		reader = io.NopCloser(r)
	}
	writer, ok := w.(io.WriteCloser)
	if !ok {
		writer = writeNopCloser{w}
	}
	client, err := NewClientWithTransport(ctx, server, &sdk.IOTransport{
		Reader: reader, Writer: writer, MaxLineLength: 8 << 20,
	})
	if err != nil {
		if closer != nil {
			_ = closer.Close()
		}
		return nil, err
	}
	client.closer = closer
	return client, nil
}

type writeNopCloser struct{ io.Writer }

func (writeNopCloser) Close() error { return nil }
