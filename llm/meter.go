package llm

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"sync"
)

// ErrTokenBudget is returned before dispatch if a model has no allocation,
// lacks a bounded output cap or cannot reserve another complete attempt.
var ErrTokenBudget = errors.New("llm: token budget denied")

// TokenLimit applies to one exact Config.Model. MaxInput must be a trusted
// upper bound on ALL input tokens for one request (including server overhead,
// tools, cached tokens and media). Use the model's enforced input window.
// Set Total to the remaining allocation at the start of this ledger.
type TokenLimit struct{ Total, MaxInput int64 }

// TokenUsage distinguishes confirmed provider totals from outstanding or
// unverifiable attempts. Cache tokens are a subset of InputTokens.
type TokenUsage struct {
	Attempts, Confirmed               int64
	InputTokens, OutputTokens         int64
	CacheReadTokens, CacheWriteTokens int64
	Reserved                          int64
	// Breached latches a provider count beyond a configured bound.
	Breached bool
}

// A checksum catches accidental edits (including valid JSON with missing
// counters). It is not authentication against a malicious local writer.
type meterFile struct {
	State    json.RawMessage
	Checksum [sha256.Size]byte
}

type meterState struct {
	Version int
	Limits  map[string]TokenLimit
	Models  map[string]TokenUsage
}

// TokenMeter is shared across providers, sessions and goroutines. The zero
// value refuses requests. A nil *TokenMeter disables metering.
type TokenMeter struct {
	mu    sync.Mutex
	state meterState
	path  string
}

// NewTokenMeter creates an in-memory meter. nil limits enable statistics only.
// A non-nil map denies unlisted models. Share one meter per quota pool.
func NewTokenMeter(limits map[string]TokenLimit) (*TokenMeter, error) {
	for model, l := range limits {
		if model == "" || l.Total < 0 || l.MaxInput <= 0 {
			return nil, fmt.Errorf("%w: invalid limits for %q", ErrTokenBudget, model)
		}
	}
	return &TokenMeter{state: meterState{1, maps.Clone(limits), make(map[string]TokenUsage)}}, nil
}

// CreateTokenMeter creates a new persistent ledger. Never replaces an existing
// file. Use a private, persistent directory and OpenTokenMeter on restart.
func CreateTokenMeter(path string, limits map[string]TokenLimit) (*TokenMeter, error) {
	m, err := NewTokenMeter(limits)
	if err != nil {
		return nil, err
	}
	if m.path, err = filepath.Abs(path); err != nil {
		return nil, err
	}
	err = m.locked(func() error {
		if _, err := os.Lstat(m.path); !os.IsNotExist(err) {
			if err != nil {
				return err
			}
			return os.ErrExist
		}
		return m.save(m.state)
	})
	if err != nil {
		return nil, err
	}
	return m, nil
}

// OpenTokenMeter resumes an existing ledger only with the same limits.
// Missing, busy or unreadable ledgers fail closed.
func OpenTokenMeter(path string, limits map[string]TokenLimit) (*TokenMeter, error) {
	m, err := NewTokenMeter(limits)
	if err != nil {
		return nil, err
	}
	if m.path, err = filepath.Abs(path); err != nil {
		return nil, err
	}
	if _, err = m.Snapshot(); err != nil {
		return nil, err
	}
	return m, nil
}

// locked serializes file updates across handles. A stale lock after a crash
// deliberately blocks dispatch until an operator verifies no writer remains.
func (m *TokenMeter) locked(fn func() error) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.path != "" {
		name := m.path + ".lock"
		f, err := os.OpenFile(name, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if err != nil {
			return err
		}
		defer os.Remove(name)
		if err = f.Close(); err != nil {
			return err
		}
	}
	return fn()
}

func (m *TokenMeter) save(s meterState) error {
	dir := filepath.Dir(m.path)
	f, err := os.CreateTemp(dir, ".tokens-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	body, err := json.Marshal(s)
	if err == nil {
		err = json.NewEncoder(f).Encode(meterFile{State: body, Checksum: sha256.Sum256(body)})
	}
	if err == nil {
		err = f.Sync()
	}
	if e := f.Close(); err == nil {
		err = e
	}
	if err != nil {
		return err
	}
	if err = os.Rename(f.Name(), m.path); err != nil {
		return err
	}
	return syncLedgerDir(dir)
}

func (m *TokenMeter) transaction(fn func(*meterState) error, write bool) error {
	return m.locked(func() error {
		s := m.state
		if m.path != "" {
			b, err := os.ReadFile(m.path)
			if err != nil {
				return err
			}
			var disk meterFile
			if json.Unmarshal(b, &disk) != nil || sha256.Sum256(disk.State) != disk.Checksum {
				return fmt.Errorf("%w: damaged ledger", ErrTokenBudget)
			}
			s = meterState{}
			if err = json.Unmarshal(disk.State, &s); err != nil {
				return err
			}
		}
		if s.Version != 1 || s.Models == nil || (s.Limits == nil) != (m.state.Limits == nil) || !maps.Equal(s.Limits, m.state.Limits) {
			return fmt.Errorf("%w: invalid ledger or changed limits", ErrTokenBudget)
		}
		if err := fn(&s); err != nil {
			return err
		}
		if write && m.path != "" {
			return m.save(s)
		}
		return nil
	})
}

// Snapshot returns a detached per-model copy, including outstanding reservations.
func (m *TokenMeter) Snapshot() (map[string]TokenUsage, error) {
	var result map[string]TokenUsage
	err := m.transaction(func(s *meterState) error { result = maps.Clone(s.Models); return nil }, false)
	return result, err
}

// TokenAttempt represents one physical send. Leaving it unsettled keeps its
// entire reservation, including after a lost response or a restart.
type TokenAttempt struct{ *reservation }

type reservation struct {
	meter   *TokenMeter
	model   string
	reserve int64
	once    sync.Once
	err     error
}

// Reserve is also the integration point for custom providers. Call it for
// each attempt before sending, then Confirm only on reliable final usage.
func (m *TokenMeter) Reserve(model string, maxOutput int) (*TokenAttempt, error) {
	if m == nil {
		return nil, nil
	}
	a := &TokenAttempt{&reservation{meter: m, model: model}}
	err := m.transaction(func(s *meterState) error {
		u := s.Models[model]
		if s.Limits != nil {
			l, ok := s.Limits[model]
			if !ok || maxOutput <= 0 || u.Breached || u.InputTokens < 0 || u.OutputTokens < 0 || u.Reserved < 0 {
				return fmt.Errorf("%w: model %q requires valid bounds", ErrTokenBudget, model)
			}
			left := l.Total
			for _, n := range []int64{u.InputTokens, u.OutputTokens, u.Reserved, l.MaxInput, int64(maxOutput)} {
				if n > left {
					return fmt.Errorf("%w: insufficient allocation for %q", ErrTokenBudget, model)
				}
				left -= n
			}
			a.reserve = l.MaxInput + int64(maxOutput)
		}
		if u.Attempts == math.MaxInt64 {
			return fmt.Errorf("%w: attempt counter overflow", ErrTokenBudget)
		}
		u.Attempts++
		u.Reserved += a.reserve
		s.Models[model] = u
		return nil
	}, true)
	if err != nil {
		return nil, err
	}
	return a, nil
}

// reliableUsage checks whether normalized usage can settle a reservation.
func reliableUsage(v Usage) bool {
	return v.InputTokens > 0 && v.OutputTokens >= 0 && v.CacheReadTokens >= 0 && v.CacheWriteTokens >= 0 &&
		v.CacheReadTokens <= v.InputTokens && v.CacheWriteTokens <= v.InputTokens-v.CacheReadTokens
}

// Confirm accepts normalized usage once. Missing or inconsistent counts
// retain the reservation. A breached bound blocks further sends for the model.
func (a *TokenAttempt) Confirm(v Usage) error {
	if a == nil {
		return nil
	}
	if a.reservation == nil {
		return fmt.Errorf("%w: uninitialized attempt", ErrTokenBudget)
	}
	a.once.Do(func() {
		if !reliableUsage(v) {
			return
		}
		breach := false
		a.err = a.meter.transaction(func(s *meterState) error {
			u := s.Models[a.model]
			if u.Reserved < a.reserve || u.Confirmed >= u.Attempts {
				return fmt.Errorf("%w: inconsistent reservation", ErrTokenBudget)
			}
			if l, ok := s.Limits[a.model]; ok {
				breach = int64(v.InputTokens) > l.MaxInput || int64(v.OutputTokens) > a.reserve-l.MaxInput
			}
			u.Breached = u.Breached || breach
			u.Reserved -= a.reserve
			u.Confirmed++
			for _, p := range []struct {
				dst *int64
				n   int
			}{{&u.InputTokens, v.InputTokens}, {&u.OutputTokens, v.OutputTokens}, {&u.CacheReadTokens, v.CacheReadTokens}, {&u.CacheWriteTokens, v.CacheWriteTokens}} {
				if int64(p.n) > math.MaxInt64-*p.dst {
					return fmt.Errorf("%w: counter overflow", ErrTokenBudget)
				}
				*p.dst += int64(p.n)
			}
			s.Models[a.model] = u
			return nil
		}, true)
		if a.err == nil && breach {
			a.err = fmt.Errorf("%w: provider exceeded reserved bound for %q", ErrTokenBudget, a.model)
		}
	})
	return a.err
}

// Do reserves one HTTP attempt. Prevent transparent redirect replays when
// budgeting. Custom transports must not perform their own hidden retries.
func (m *TokenMeter) Do(client *http.Client, req *http.Request, model string, maxOutput int) (*http.Response, *TokenAttempt, error) {
	if m == nil {
		resp, err := client.Do(req)
		return resp, nil, err
	}
	if err := req.Context().Err(); err != nil {
		return nil, nil, err
	}
	a, err := m.Reserve(model, maxOutput)
	if err != nil {
		return nil, nil, err
	}
	if m.state.Limits != nil {
		c := *client
		c.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
		client = &c
	}
	resp, err := client.Do(req)
	return resp, a, err
}

// Flush the renamed directory entry where directory sync is supported.
func syncLedgerDir(dir string) error {
	if runtime.GOOS == "windows" {
		return nil
	}
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer d.Close()
	return d.Sync()
}
