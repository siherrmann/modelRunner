package pipeline

import "context"

// fakePipeline is a tiny in-memory Pipeline[T] that replays fixed events.
type fakePipeline[T any] struct {
	events []T
	// applied records the Options resolved by the last NewSession call.
	applied Options
}

func (m *fakePipeline[T]) NewSession(ctx context.Context, opts ...Option) (Session[T], error) {
	m.applied = DefaultOptions()
	m.applied.Apply(opts...)
	return &fakeSession[T]{events: m.events}, nil
}

func (m *fakePipeline[T]) Close() error { return nil }

type fakeSession[T any] struct {
	events []T
	input  any
}

func (s *fakeSession[T]) Prefill(input any) error {
	s.input = input
	return nil
}

func (s *fakeSession[T]) Run() <-chan T {
	ch := make(chan T, len(s.events))
	for _, ev := range s.events {
		ch <- ev
	}
	close(ch)
	return ch
}

func (s *fakeSession[T]) Close() error { return nil }
