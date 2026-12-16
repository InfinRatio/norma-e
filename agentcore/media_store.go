package agentcore

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// MediaStore holds immutable raw bytes keyed by their lowercase SHA-256.
// Hosts must retain objects for as long as any transcript references them.
type MediaStore interface {
	Put(context.Context, string, []byte) error
	Get(context.Context, string) ([]byte, error)
}

// FileMediaStore uses a host-controlled private directory. Do not share it
// with untrusted writers or expose it through agent filesystem tools.
type FileMediaStore string

func digest(data []byte) string { return fmt.Sprintf("%x", sha256.Sum256(data)) }
func (dir FileMediaStore) Put(ctx context.Context, id string, data []byte) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if dir == "" || digest(data) != id {
		return errors.New("media: invalid store or content digest")
	}
	if err := os.MkdirAll(string(dir), 0700); err != nil {
		return err
	}
	path := filepath.Join(string(dir), id)
	if _, err := os.Lstat(path); err == nil {
		_, err = dir.Get(ctx, id)
		return err
	} else if !os.IsNotExist(err) {
		return err
	}
	f, err := os.CreateTemp(string(dir), ".writing-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, err = f.Write(data)
	if err == nil {
		err = f.Sync()
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
func (dir FileMediaStore) Get(ctx context.Context, id string) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if _, err := hex.DecodeString(id); err != nil || len(id) != 64 || dir == "" {
		return nil, errors.New("media: invalid store or key")
	}
	data, err := os.ReadFile(filepath.Join(string(dir), id))
	if err != nil {
		return nil, err
	}
	if digest(data) != id {
		return nil, errors.New("media: corrupt attachment")
	}
	return data, nil
}
