package memory

import "context"

// Backend is the authority for one session's long-term memories. Bind the
// authorized principal and namespace in the implementation. Recall calls can
// run concurrently. Honor cancellation and return errors for failed operations.
type Backend interface {
	// Search returns up to limit matches (positive limit), best first.
	// Set Memory.ModTime for age and staleness notices. Path is optional.
	Search(ctx context.Context, query string, limit int) ([]Memory, error)
	// SaveMemory creates or updates a fact by name. Return nil only after
	// the write commits. The host owns validation and authorization.
	SaveMemory(ctx context.Context, m Memory) error
}

// IndexBackend is required only for IncludeIndexInPrompt. Return the index
// body visible to this principal. The SDK supplies the system prompt heading.
type IndexBackend interface {
	Backend
	MemoryIndex(ctx context.Context) (string, error)
}

var _ IndexBackend = (*Store)(nil)

// Search preserves the file store's best-effort relevance lookup.
func (s *Store) Search(ctx context.Context, query string, limit int) ([]Memory, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return s.Relevant(query, limit), nil
}

// SaveMemory delegates to the existing Markdown writer.
func (s *Store) SaveMemory(ctx context.Context, m Memory) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return s.Save(m)
}

// MemoryIndex returns the file store's best-effort MEMORY.md contents.
func (s *Store) MemoryIndex(ctx context.Context) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	return s.Index(), nil
}
