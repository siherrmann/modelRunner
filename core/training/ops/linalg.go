package ops

import (
	"runtime"
	"sync"
)

// parallelFor splits [0,n) into contiguous chunks across the available cores.
func parallelFor(n int, fn func(lo, hi int)) {
	if n <= 0 {
		return
	}
	w := runtime.GOMAXPROCS(0)
	if w > n {
		w = n
	}
	if w <= 1 {
		fn(0, n)
		return
	}
	var wg sync.WaitGroup
	chunk := (n + w - 1) / w
	for lo := 0; lo < n; lo += chunk {
		hi := lo + chunk
		if hi > n {
			hi = n
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			fn(lo, hi)
		}(lo, hi)
	}
	wg.Wait()
}

func parallelWorkers(n int) int {
	w := runtime.GOMAXPROCS(0)
	if w > n {
		w = n
	}
	if w < 1 {
		w = 1
	}
	return w
}

// parallelChunks splits [0,n) into exactly w contiguous chunks (some may be
// empty) and passes each worker its index, so callers can keep per-worker
// partial results and reduce afterwards.
func parallelChunks(n, w int, fn func(idx, lo, hi int)) {
	var wg sync.WaitGroup
	chunk := (n + w - 1) / w
	for idx := 0; idx < w; idx++ {
		lo := idx * chunk
		hi := lo + chunk
		if hi > n {
			hi = n
		}
		if lo >= hi {
			continue
		}
		wg.Add(1)
		go func(idx, lo, hi int) {
			defer wg.Done()
			fn(idx, lo, hi)
		}(idx, lo, hi)
	}
	wg.Wait()
}

// ParallelFor is exported for backends and tests that need the same split.
func ParallelFor(n int, fn func(lo, hi int)) { parallelFor(n, fn) }

func dot(a, b []float32) float32 {
	n := len(a)
	b = b[:n]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < n; i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

func axpy(alpha float32, x, y []float32) {
	n := len(x)
	y = y[:n]
	for i := 0; i < n; i++ {
		y[i] += alpha * x[i]
	}
}

// GemmNT: c[m,n] (+)= a[m,k] . b[n,k]^T. b is stored row-per-output, so each
// output element is a contiguous dot product.
func GemmNT(c, a, b []float32, m, n, k int, acc bool) {
	parallelFor(m, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			ar := a[i*k : (i+1)*k]
			cr := c[i*n : (i+1)*n]
			for j := 0; j < n; j++ {
				v := dot(ar, b[j*k:(j+1)*k])
				if acc {
					cr[j] += v
				} else {
					cr[j] = v
				}
			}
		}
	})
}

// GemmNN: c[m,n] (+)= a[m,k] . b[k,n].
func GemmNN(c, a, b []float32, m, n, k int, acc bool) {
	parallelFor(m, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			cr := c[i*n : (i+1)*n]
			if !acc {
				clear(cr)
			}
			ar := a[i*k : (i+1)*k]
			for p := 0; p < k; p++ {
				if ar[p] != 0 {
					axpy(ar[p], b[p*n:(p+1)*n], cr)
				}
			}
		}
	})
}

// GemmTN: c[m,n] (+)= a[k,m]^T . b[k,n]. Used for weight gradients
// (dW = dY^T . X): parallel over the output rows so no two goroutines write
// the same row.
func GemmTN(c, a, b []float32, m, n, k int, acc bool) {
	parallelFor(m, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			cr := c[i*n : (i+1)*n]
			if !acc {
				clear(cr)
			}
			for p := 0; p < k; p++ {
				if v := a[p*m+i]; v != 0 {
					axpy(v, b[p*n:(p+1)*n], cr)
				}
			}
		}
	})
}
