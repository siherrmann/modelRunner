package llm

import "sort"

// lengthOrder returns the row order a batch is best run in: longest prompt first,
// ties keeping their given order.
//
// The engine prefills only the rows that still have prompt left, as one
// contiguous run of rows (see prefillSpan), so with the longest rows first the
// rows still working are always a prefix and each shorter row stops costing
// compute the moment its own prompt is done. In any other order the run has to
// span the idle rows between two working ones, which then ride along as padding.
func lengthOrder(prompts [][]int32) []int {
	order := make([]int, len(prompts))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return len(prompts[order[a]]) > len(prompts[order[b]]) })
	return order
}

// inOrder returns in rearranged so that element i is in[order[i]]; nil stays nil.
func inOrder[T any](in []T, order []int) []T {
	if in == nil {
		return nil
	}
	out := make([]T, len(in))
	for i, from := range order {
		out[i] = in[from]
	}
	return out
}

// backInOrder undoes inOrder: element order[i] of the result is in[i].
func backInOrder[T any](in []T, order []int) []T {
	if in == nil {
		return nil
	}
	out := make([]T, len(in))
	for i, to := range order {
		if i < len(in) {
			out[to] = in[i]
		}
	}
	return out
}

// orderedOnToken lets a streaming callback keep speaking in the caller's row
// numbers while the engine runs the rows in lengthOrder.
func orderedOnToken(onToken func(seq int, text string), order []int) func(seq int, text string) {
	if onToken == nil {
		return nil
	}
	return func(seq int, text string) {
		if seq >= 0 && seq < len(order) {
			seq = order[seq]
		}
		onToken(seq, text)
	}
}

// restoreOrder puts a call's per-row results back in the caller's row order.
func restoreOrder(texts []string, stats *BatchedStats, order []int) []string {
	if stats != nil && len(stats.Truncated) == len(order) {
		stats.Truncated = backInOrder(stats.Truncated, order)
	}
	if len(texts) != len(order) {
		return texts
	}
	return backInOrder(texts, order)
}
