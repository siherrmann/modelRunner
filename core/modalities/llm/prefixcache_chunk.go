package llm

import "sort"

// addCheckpoint records a recurrent-state checkpoint at pos for region r, as if the
// region had been prefilled to there in this process. The chunk store uses it to
// hand a state it loaded from disk to the hybrid resume path, which looks
// checkpoints up with checkpointAt.
func (c *prefixCache) addCheckpoint(r, pos int, blob []byte) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if r < 0 || r >= len(c.entries) {
		return
	}
	e := &c.entries[r]
	e.ckpts = dedupeCheckpoints(append(e.ckpts, kvCkpt{pos: pos, blob: blob}))
}

// mergeStops adds the caller's requested checkpoint positions (inside (from+MIN_CHECKPOINT_SPAN, promptLen-1)) to the learned ones, ascending, no duplicates.
func mergeStops(learned, asked []int, from, promptLen int) []int {
	seen := map[int]bool{}
	var out []int
	for _, s := range append(append([]int(nil), learned...), asked...) {
		if s >= from+MIN_CHECKPOINT_SPAN && s < promptLen-1 && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	sort.Ints(out)
	return out
}
