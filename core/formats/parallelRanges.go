package formats

import (
	"runtime"
	"sync"
)

// ParallelRanges splits 0..n among the processors, runs every part and waits for all of them.
func ParallelRanges(n int, run func(lo, hi int)) {
	workers := min(runtime.NumCPU(), n)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			run(w*n/workers, (w+1)*n/workers)
		}()
	}
	wg.Wait()
}
