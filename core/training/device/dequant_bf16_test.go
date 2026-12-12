package device_test

import (
	"encoding/binary"
	"github.com/siherrmann/modelrunner/core/training/device"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/modelrunner/core/training/internal/gradcheck"
	"github.com/siherrmann/modelrunner/core/training/internal/torchtest"
	"github.com/siherrmann/modelrunner/core/training/ops"
	"github.com/siherrmann/modelrunner/core/training/weights"
)

// quantCase: ggml type, bytes per block, elements per block, offsets (in the block) of fp16 scale fields that must stay finite.
type quantCase struct {
	name       string
	typ        uint32
	blkBytes   int
	blkElems   int
	scaleAt    []int
	halfValues bool // the whole payload is fp16 / bf16 values
}

var quantCases = []quantCase{
	{"q4_0", 2, 18, 32, []int{0}, false},
	{"q4_1", 3, 20, 32, []int{0, 2}, false},
	{"q8_0", 8, 34, 32, []int{0}, false},
	{"q4_k", 12, 144, 256, []int{0, 2}, false},
	{"q5_k", 13, 176, 256, []int{0, 2}, false},
	{"q6_k", 14, 210, 256, []int{208}, false},
	{"pq2_0", 142, 34, 128, []int{0}, false},
	{"f16", 1, 2, 1, nil, true},
	{"bf16", 30, 2, 1, nil, true},
}

func randQuantRaw(rng *rand.Rand, c quantCase, out, in int) []byte {
	n := out * in / c.blkElems
	raw := make([]byte, n*c.blkBytes)
	rng.Read(raw)
	for b := 0; b < n; b++ {
		p := raw[b*c.blkBytes : (b+1)*c.blkBytes]
		for _, at := range c.scaleAt {
			binary.LittleEndian.PutUint16(p[at:], uint16(f16(0.01+0.02*rng.Float32())))
		}
		if c.halfValues {
			v := float32(rng.NormFloat64())
			if c.typ == 30 {
				binary.LittleEndian.PutUint16(p, uint16(math.Float32bits(v)>>16))
			} else {
				binary.LittleEndian.PutUint16(p, uint16(f16(v)))
			}
		}
	}
	return raw
}

// TestDequantBF16MatchesHost: the device products on the one-pass bf16 decode match the host weight's exact f32 decode and product for
// every stored type the trainer loads, whole-matrix and row-chunked (huge LM heads). Only the bf16 rounding of the operands differs.
func TestDequantBF16MatchesHost(t *testing.T) {
	s := session(t)
	rng := rand.New(rand.NewSource(8))
	const out, in, m = 136, 512, 70
	for _, chunkRows := range []int{0, 36, 64} { // 0: whole matrix at once; the others force the row-chunked path
		restore := func() {}
		if chunkRows > 0 {
			restore = device.SetChunkElems(chunkRows * in)
		}
		for _, c := range quantCases {
			raw := randQuantRaw(rng, c, out, in)
			host, err := weights.NewQWeight(c.name, raw, c.typ, out, in)
			if err != nil {
				t.Logf("%s: no host decoder (%v), case skipped", c.name, err)
				continue
			}
			w, err := s.UploadQuantized(raw, c.typ, out, in)
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			dw := w.(ops.DevWeight)
			x := gradcheck.Randn(rng, 1, m, in)
			dy := gradcheck.Randn(rng, 1, m, out)
			yh, dxh := make([]float32, m*out), make([]float32, m*in)
			host.MulT(x.Data, m, yh)
			host.MulBack(dy.Data, m, dxh)
			xc, dc := x.Clone(), dy.Clone()
			xc.Transient, dc.Transient = true, true
			y, dx := dw.MulTDev(s, xc, m), dw.MulBackDev(s, dc, m)
			if e := torchtest.RelRMS(y.Host(), yh); e > 1e-2 {
				t.Errorf("%s chunk %d: MulTDev rel-RMS %.2e vs host", c.name, chunkRows, e)
			}
			if e := torchtest.RelRMS(dx.Host(), dxh); e > 1e-2 {
				t.Errorf("%s chunk %d: MulBackDev rel-RMS %.2e vs host", c.name, chunkRows, e)
			}
		}
		restore()
	}
}
