package audio

import (
	"fmt"
	"runtime"

	"github.com/siherrmann/gpuer/backend"
)

// GPU resampling of the audio front ends (Gemma 4, Nemotron/Parakeet). Linear
// interpolation resampling is a periodic linear map: with g = gcd(from, to),
// every L = to/g output samples consume M = from/g input samples, and output
// sample l of block j reads the input at j*M + l*M/L with the same two
// interpolation weights in every block. So the whole clip is ONE matmul of the
// overlapping block frames [nBlocks][M+1] with a constant weight table
// [L][M+1] (two non-zeros per row), which runs on every backend with the
// existing MatMul op and no new kernel. The host only lays the PCM out as
// overlapping blocks (copies, last sample replicated past the end like a
// clamped reference) and builds the small constant table, exactly like the DFT
// basis of the mel stage.

// resampleMaxTable bounds the weight table (floats). Common rate pairs (44.1k,
// 48k, 22.05k, 8k, ... -> 16k) need at most ~70k floats; exotic pairs with a
// huge reduced ratio (for example 44101 -> 16000) are rejected.
const resampleMaxTable = 4 << 20

func resampleGCD(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// ResampleOutLen is the number of output samples Resample produces for n input
// samples.
func ResampleOutLen(n, fromRate, toRate int) int {
	ratio := float64(fromRate) / float64(toRate)
	return int(float64(n) / ratio)
}

// resampleTable returns the constant interpolation table as row-major
// [L][M+1] together with L (outputs per block) and M (inputs per block).
func resampleTable(fromRate, toRate int) (w []float32, L, M int, err error) {
	if fromRate <= 0 || toRate <= 0 {
		return nil, 0, 0, fmt.Errorf("audio: invalid resample rates %d -> %d", fromRate, toRate)
	}
	g := resampleGCD(fromRate, toRate)
	L, M = toRate/g, fromRate/g
	if L*(M+1) > resampleMaxTable {
		return nil, 0, 0, fmt.Errorf("audio: unsupported resample %d -> %d Hz (reduced ratio %d:%d too large)", fromRate, toRate, M, L)
	}
	w = make([]float32, L*(M+1))
	for l := 0; l < L; l++ {
		num := l * M
		idx0 := num / L
		frac := float32(float64(num%L) / float64(L))
		w[l*(M+1)+idx0] = 1 - frac
		w[l*(M+1)+idx0+1] += frac
	}
	return w, L, M, nil
}

// resampleFrames lays pcm out as nBlocks overlapping blocks of M+1 samples
// (block j starts at j*M); positions past the end repeat the last sample. Pure
// data layout.
func resampleFrames(pcm []float32, M, nBlocks int) []float32 {
	frames := make([]float32, nBlocks*(M+1))
	for j := 0; j < nBlocks; j++ {
		row := frames[j*(M+1) : (j+1)*(M+1)]
		start := j * M
		n := 0
		if start < len(pcm) {
			n = copy(row, pcm[start:])
		}
		if n < len(row) && len(pcm) > 0 {
			last := pcm[len(pcm)-1]
			for i := n; i < len(row); i++ {
				row[i] = last
			}
		}
	}
	return frames
}

// Resample converts pcm from fromRate to toRate (linear interpolation) on the
// device behind eng and returns the host copy. It is the single resampler of
// the media pipelines; the interpolation itself is one MatMul. Equal rates (or
// an empty input) return pcm unchanged; an input too short to yield one output
// sample returns nil.
func Resample(ctx backend.DriverContext, eng backend.MathEngine, pcm []float32, fromRate, toRate int) ([]float32, error) {
	if fromRate == toRate || len(pcm) == 0 {
		return pcm, nil
	}
	outLen := ResampleOutLen(len(pcm), fromRate, toRate)
	if outLen == 0 {
		return nil, nil
	}
	w, L, M, err := resampleTable(fromRate, toRate)
	if err != nil {
		return nil, err
	}
	nBlocks := (outLen + L - 1) / L
	frames := resampleFrames(pcm, M, nBlocks)
	b := newProgBuilder(eng, ctx)
	dFrames, err := b.buf(len(frames))
	if err != nil {
		b.release()
		return nil, fmt.Errorf("audio: resample alloc: %w", err)
	}
	dW, err := b.up(w)
	if err != nil {
		b.release()
		return nil, fmt.Errorf("audio: resample alloc: %w", err)
	}
	dOut, err := b.buf(nBlocks * L)
	if err != nil {
		b.release()
		return nil, fmt.Errorf("audio: resample alloc: %w", err)
	}
	// [nBlocks, L] = frames . W^T
	b.call("MatMulCustom", dFrames, dW, dOut, nBlocks, L, M+1, false, true)
	if err := b.rec.Err(); err != nil {
		b.release()
		return nil, fmt.Errorf("audio: resample matmul: %w", err)
	}
	dp, err := b.build()
	if err != nil {
		return nil, fmt.Errorf("audio: resample compile: %w", err)
	}
	defer dp.close()
	if err := ctx.Driver.MemcpyH2DAsync(dFrames, f32ToBytes(frames), ctx.Stream); err != nil {
		return nil, fmt.Errorf("audio: resample upload: %w", err)
	}
	if err := dp.prog.Launch(); err != nil {
		return nil, fmt.Errorf("audio: resample launch: %w", err)
	}
	if err := ctx.Driver.CommitDeferred(ctx.Stream); err != nil {
		return nil, fmt.Errorf("audio: resample commit: %w", err)
	}
	out := make([]float32, nBlocks*L)
	if err := backend.ReadSlice(ctx.Driver, dOut, out); err != nil {
		return nil, fmt.Errorf("audio: resample download: %w", err)
	}
	runtime.KeepAlive(frames)
	return out[:outLen], nil
}
