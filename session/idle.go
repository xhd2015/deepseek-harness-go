package session

import (
	"sync"
	"time"
)

func (s *Store) openLock(id string) *sync.Mutex {
	var hash uint32
	for i := range len(id) {
		hash = hash*31 + uint32(id[i])
	}
	return &s.openLocks[hash%uint32(len(s.openLocks))]
}

func (s *Store) trackLocked(opened *Session) {
	s.open[opened.ID()] = opened
	if s.idleTimer == nil {
		s.idleTimer = time.AfterFunc(s.idleTTL, s.sweepIdle)
	}
}

func (s *Store) sweepIdle() {
	s.mu.Lock()
	ids := make([]string, 0, len(s.open))
	for id := range s.open {
		ids = append(ids, id)
	}
	s.mu.Unlock()
	now := time.Now()
	next := s.idleTTL
	for _, id := range ids {
		lock := s.openLock(id)
		lock.Lock()
		s.mu.Lock()
		opened := s.open[id]
		s.mu.Unlock()
		if opened != nil {
			opened.mu.Lock()
			wait := s.idleTTL - now.Sub(opened.lastAccess)
			if wait <= 0 && !opened.busy {
				// A follower reconnects from the durable cursor when its feed
				// closes. A passive connection never pins the log forever.
				_ = opened.closeLocked()
				opened.mu.Unlock()
				s.mu.Lock()
				if s.open[id] == opened {
					delete(s.open, id)
				}
				s.mu.Unlock()
			} else {
				opened.mu.Unlock()
				if wait > 0 && wait < next {
					next = wait
				}
			}
		}
		lock.Unlock()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.idleTimer = nil
	if !s.closed && len(s.open) != 0 {
		s.idleTimer = time.AfterFunc(next, s.sweepIdle)
	}
}
