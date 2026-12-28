package vlm

import (
	"fmt"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
)

// audioHarness opens the synthetic audio tower on the CPU platform.
type audioHarness struct {
	env  *cpuEnv
	spec *Gemma4AudioSpec
	enc  *Gemma4AudioEncoder
}

func newAudioHarness(t *testing.T, clipped bool, mutate func(*Gemma4AudioSpec)) *audioHarness {
	t.Helper()
	env := newCPUEnv(t)
	spec := tinyGemma4AudioSpec()
	spec.UseClippedLinears = clipped
	if mutate != nil {
		mutate(spec)
	}
	enc, err := NewGemma4AudioEncoder(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(tinyGemma4AudioSpec(), clipped), spec)
	require.NoError(t, err)
	t.Cleanup(enc.Close)
	return &audioHarness{env: env, spec: spec, enc: enc}
}

// encode runs the tower and downloads the [tokens, LLMHiddenDim] soft tokens.
func (h *audioHarness) encode(t *testing.T, pcm []float32, sr int) ([]float32, int) {
	t.Helper()
	d, n, err := h.enc.Encode(pcm, sr)
	require.NoError(t, err)
	require.NotNil(t, d)
	out := downloadF32(t, h.env.G.Driver, d, n*h.spec.LLMHiddenDim)
	require.NoError(t, h.env.G.Driver.Free(d))
	return out, n
}

func TestNewGemma4AudioEncoder(t *testing.T) {
	t.Run("builds the tower from a synthetic checkpoint", func(t *testing.T) {
		h := newAudioHarness(t, false, nil)
		assert.Len(t, h.enc.layers, 1)
		assert.NotEmpty(t, h.enc.owned)
		assert.NotNil(t, h.enc.posenc)
		assert.Equal(t, 6, h.enc.LLMHiddenDim())
		for _, v := range h.enc.layers[0].perDim {
			assert.Greater(t, v, float32(0), "softplus-scaled query scale is positive")
		}
	})

	t.Run("reads clip bounds when use_clipped_linears is set", func(t *testing.T) {
		h := newAudioHarness(t, true, nil)
		l := h.enc.layers[0].q
		assert.True(t, l.clip.inOn)
		assert.True(t, l.clip.outOn)
		assert.Equal(t, float32(-3), l.clip.inMin)
		assert.Equal(t, float32(3), l.clip.inMax)
		assert.Equal(t, float32(-4), l.clip.outMin)
		assert.Equal(t, float32(4), l.clip.outMax)
	})

	t.Run("ignores clip tensors when use_clipped_linears is off", func(t *testing.T) {
		env := newCPUEnv(t)
		spec := tinyGemma4AudioSpec()
		enc, err := NewGemma4AudioEncoder(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(spec, true), spec)
		require.NoError(t, err)
		defer enc.Close()
		assert.False(t, enc.layers[0].q.clip.inOn)
		assert.False(t, enc.layers[0].q.clip.outOn)
	})

	t.Run("an mmproj-style provider without clip scalars leaves clamps off", func(t *testing.T) {
		h := newAudioHarness(t, false, func(s *Gemma4AudioSpec) { s.UseClippedLinears = true })
		assert.False(t, h.enc.layers[0].q.clip.inOn)
	})

	t.Run("omitted rms_norm_eps defaults to 1e-6", func(t *testing.T) {
		h := newAudioHarness(t, false, func(s *Gemma4AudioSpec) { s.RMSNormEps = 0 })
		assert.InDelta(t, 1e-6, h.enc.spec.RMSNormEps, 1e-12)
	})

	env := newCPUEnv(t)
	build := func(mutate func(*Gemma4AudioSpec)) error {
		spec := tinyGemma4AudioSpec()
		if mutate != nil {
			mutate(spec)
		}
		enc, err := NewGemma4AudioEncoder(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(tinyGemma4AudioSpec(), false), spec)
		if err == nil {
			enc.Close()
		}
		return err
	}

	t.Run("requires driver engine provider and spec", func(t *testing.T) {
		_, err := NewGemma4AudioEncoder(nil, nil, nil, nil, nil)
		assert.ErrorContains(t, err, "all required")
		_, err = NewGemma4AudioEncoder(env.G.Driver, env.G.Engine, env.Stream, tinyGemma4AudioProvider(tinyGemma4AudioSpec(), false), nil)
		assert.ErrorContains(t, err, "all required")
	})
	t.Run("wrong number of subsampling channels errors", func(t *testing.T) {
		assert.ErrorContains(t, build(func(s *Gemma4AudioSpec) { s.ConvChannels = [2]int{2, 0} }), "subsampling channel")
	})
	t.Run("nonzero right attention context is unsupported", func(t *testing.T) {
		assert.ErrorContains(t, build(func(s *Gemma4AudioSpec) { s.ContextRight = 4 }), "attention_context_right")
	})
	t.Run("mel bin mismatch errors", func(t *testing.T) {
		assert.ErrorContains(t, build(func(s *Gemma4AudioSpec) { s.NumMelBins = 80 }), "mel bins")
	})
	t.Run("zero attention heads is rejected with an error", func(t *testing.T) {
		assert.Error(t, build(func(s *Gemma4AudioSpec) { s.NumHeads = 0 }))
	})
	t.Run("incomplete spec errors", func(t *testing.T) {
		assert.ErrorContains(t, build(func(s *Gemma4AudioSpec) { s.NumLayers = 0 }), "incomplete spec")
		assert.ErrorContains(t, build(func(s *Gemma4AudioSpec) { s.LogitCap = 0 }), "incomplete spec")
	})
	t.Run("attention window wider than the positional table errors", func(t *testing.T) {
		assert.ErrorContains(t, build(func(s *Gemma4AudioSpec) { s.ContextLeft = 100 }), "wider than")
	})
	t.Run("missing weight errors", func(t *testing.T) {
		p := tinyGemma4AudioProvider(tinyGemma4AudioSpec(), false)
		delete(p.tensors, "model.audio_tower.output_proj.weight")
		_, err := NewGemma4AudioEncoder(env.G.Driver, env.G.Engine, env.Stream, p, tinyGemma4AudioSpec())
		assert.ErrorContains(t, err, "output_proj.weight")
	})
	t.Run("per_dim_scale of the wrong length errors", func(t *testing.T) {
		p := tinyGemma4AudioProvider(tinyGemma4AudioSpec(), false)
		p.tensors["model.audio_tower.layers.0.self_attn.per_dim_scale"] = []float32{1, 2}
		_, err := NewGemma4AudioEncoder(env.G.Driver, env.G.Engine, env.Stream, p, tinyGemma4AudioSpec())
		assert.ErrorContains(t, err, "per_dim_scale")
	})
}

func TestGemma4AudioEncoder_Close(t *testing.T) {
	t.Run("nil tower is a no-op", func(t *testing.T) {
		var a *Gemma4AudioEncoder
		assert.NotPanics(t, a.Close)
	})

	t.Run("frees every owned buffer once", func(t *testing.T) {
		d := mocks.NewMockGPUDriver(t)
		p1, p2 := mocks.NewMockDevicePtr(t), mocks.NewMockDevicePtr(t)
		d.EXPECT().Free(p1).Return(nil).Once()
		d.EXPECT().Free(p2).Return(nil).Once()
		a := &Gemma4AudioEncoder{drv: d, owned: []backend.DevicePtr{p1, nil, p2}}
		a.Close()
		assert.Nil(t, a.owned)
		a.Close() // second close must not free again (mock is strict)
	})

	t.Run("closes a real tower", func(t *testing.T) {
		h := newAudioHarness(t, false, nil)
		h.enc.Close()
		assert.Nil(t, h.enc.owned)
	})
}

func TestGemma4AudioEncoder_LLMHiddenDim(t *testing.T) {
	assert.Equal(t, 2560, (&Gemma4AudioEncoder{spec: Gemma4AudioSpec{LLMHiddenDim: 2560}}).LLMHiddenDim())
}

func TestGemma4AudioEncoder_numRelPositions(t *testing.T) {
	tests := []struct {
		name         string
		chunk, left  int
		wantPosition int
	}{
		{"shipped window", 12, 13, 13},
		{"smaller window", 4, 5, 5},
		{"odd context", 7, 8, 8},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			a := &Gemma4AudioEncoder{spec: Gemma4AudioSpec{ChunkSize: tc.chunk, ContextLeft: tc.left}}
			assert.Equal(t, tc.wantPosition, a.numRelPositions())
		})
	}
}

func TestGemma4AudioEncoder_NumSoftTokens(t *testing.T) {
	a := &Gemma4AudioEncoder{}
	tests := []struct {
		name       string
		samples    int
		sampleRate int
		want       int
	}{
		{"empty clip", 0, 16000, 0},
		{"too short for a frame", 160, 16000, 0},
		{"half a second", 8000, 16000, 13},
		{"one second", 16000, 16000, 25},
		{"unknown rate is treated as 16 kHz", 8000, 0, 13},
		{"8 kHz clip is scaled to 16 kHz", 4000, 8000, 13},
		{"48 kHz clip is scaled to 16 kHz", 24000, 48000, 13},
		{"clips over 30 s are capped", 600000, 16000, 750},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, a.NumSoftTokens(tc.samples, tc.sampleRate))
		})
	}
}

func TestGemma4AudioEncoder_EncodeRaw(t *testing.T) {
	h := newAudioHarness(t, false, nil)

	t.Run("returns the tower output before the text projection", func(t *testing.T) {
		d, n, err := h.enc.EncodeRaw(synthPCM(8000), 16000)
		require.NoError(t, err)
		defer h.env.G.Driver.Free(d)
		assert.Equal(t, 13, n)
		out := downloadF32(t, h.env.G.Driver, d, n*h.spec.OutputDim)
		assert.True(t, allFinite(out))
		assert.NotEqual(t, make([]float32, len(out)), out)
	})

	t.Run("a clip below one frame errors", func(t *testing.T) {
		d, n, err := h.enc.EncodeRaw(synthPCM(100), 16000)
		assert.ErrorContains(t, err, "too short")
		assert.Nil(t, d)
		assert.Zero(t, n)
	})

}

func TestGemma4AudioEncoder_Project(t *testing.T) {
	h := newAudioHarness(t, false, nil)
	t.Run("RMS-normalises and projects into the text width", func(t *testing.T) {
		const n = 3
		o := h.spec.OutputDim
		raw := make([]float32, n*o)
		for i := range raw {
			raw[i] = float32(i%o+1) * float32(1+i/o)
		}
		dRaw, err := backendAlloc(h.env.G.Driver, raw)
		require.NoError(t, err)
		d, err := h.enc.Project(dRaw, n)
		require.NoError(t, err)
		defer h.env.G.Driver.Free(d)
		got := downloadF32(t, h.env.G.Driver, d, n*h.spec.LLMHiddenDim)

		w := tinyGemma4AudioProvider(h.spec, false).tensors["model.embed_audio.embedding_projection.weight"]
		for r := 0; r < n; r++ {
			var ss float64
			for c := 0; c < o; c++ {
				ss += float64(raw[r*o+c]) * float64(raw[r*o+c])
			}
			inv := 1 / math.Sqrt(ss/float64(o)+float64(h.spec.RMSNormEps))
			for j := 0; j < h.spec.LLMHiddenDim; j++ {
				var want float64
				for c := 0; c < o; c++ {
					want += float64(raw[r*o+c]) * inv * float64(w[j*o+c])
				}
				assert.InDelta(t, want, got[r*h.spec.LLMHiddenDim+j], 1e-4, "row %d col %d", r, j)
			}
		}
	})
}

func TestGemma4AudioEncoder_Encode(t *testing.T) {
	h := newAudioHarness(t, false, nil)

	t.Run("produces finite soft tokens of the text width", func(t *testing.T) {
		out, n := h.encode(t, synthPCM(8000), 16000)
		assert.Equal(t, 13, n)
		assert.Len(t, out, 13*h.spec.LLMHiddenDim)
		assert.True(t, allFinite(out))
		assert.NotEqual(t, make([]float32, len(out)), out)
	})

	t.Run("token count agrees with NumSoftTokens", func(t *testing.T) {
		for _, n := range []int{400, 1600, 8000, 16000} {
			_, got := h.encode(t, synthPCM(n), 16000)
			assert.Equal(t, h.enc.NumSoftTokens(n, 16000), got, "samples=%d", n)
		}
	})

	t.Run("deterministic", func(t *testing.T) {
		a, _ := h.encode(t, synthPCM(8000), 16000)
		b, _ := h.encode(t, synthPCM(8000), 16000)
		assert.Equal(t, a, b)
	})

	t.Run("different audio gives different tokens", func(t *testing.T) {
		quiet := synthPCM(8000)
		for i := range quiet {
			quiet[i] *= 0.05
			quiet[i] += float32(math.Sin(float64(i)*0.9)) * 0.3
		}
		a, _ := h.encode(t, synthPCM(8000), 16000)
		b, _ := h.encode(t, quiet, 16000)
		assert.NotEqual(t, a, b)
	})

	t.Run("a clip below one frame errors", func(t *testing.T) {
		d, n, err := h.enc.Encode(synthPCM(100), 16000)
		assert.ErrorContains(t, err, "too short")
		assert.Nil(t, d)
		assert.Zero(t, n)
	})

	t.Run("empty clip errors", func(t *testing.T) {
		_, _, err := h.enc.Encode(nil, 16000)
		assert.Error(t, err)
	})

	t.Run("other sample rates are resampled", func(t *testing.T) {
		pcm8 := make([]float32, 4000)
		for i := range pcm8 {
			pcm8[i] = float32(0.5 * math.Sin(2*math.Pi*440*float64(i)/8000))
		}
		out, n := h.encode(t, pcm8, 8000)
		assert.Equal(t, h.enc.NumSoftTokens(4000, 8000), n)
		assert.True(t, allFinite(out))
	})

	t.Run("short clip reproduces the leading tokens of a longer run", func(t *testing.T) {
		// A clip under 16 tokens takes the internal padding path. The tower only
		// looks back (apart from the conv stem lookahead), so all but the last
		// two tokens must agree with the same audio inside a longer clip.
		pcm := synthPCM(16000)
		for i := range pcm {
			pcm[i] += float32(math.Sin(float64(i)*0.013)) * 0.2
		}
		full, _ := h.encode(t, pcm, 16000)
		short, n := h.encode(t, pcm[:2000], 16000)
		require.Less(t, n, 16)
		require.Greater(t, n, 2)
		dim := h.spec.LLMHiddenDim
		for i := 0; i < (n-2)*dim; i++ {
			require.InDelta(t, full[i], short[i], 1e-3, "element %d", i)
		}
	})

	t.Run("clipped linears run too", func(t *testing.T) {
		hc := newAudioHarness(t, true, nil)
		out, n := hc.encode(t, synthPCM(8000), 16000)
		assert.Equal(t, 13, n)
		assert.True(t, allFinite(out))
	})

	for _, tc := range []struct {
		name    string
		clipped bool
		samples int
	}{
		{"matches the CPU reference below the internal padding", false, 8000},
		{"matches the CPU reference past the internal padding", false, 16000},
		{"matches the CPU reference with clipped linears", true, 8000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hh := newAudioHarness(t, tc.clipped, nil)
			pcm := synthPCM(tc.samples)
			for i := range pcm {
				pcm[i] += float32(math.Sin(float64(i)*0.011)) * 0.2
			}
			got, n := hh.encode(t, pcm, 16000)
			want, wantN := refGemma4AudioTower(t, hh.spec, tinyGemma4AudioProvider(hh.spec, tc.clipped).tensors, pcm)
			require.Equal(t, wantN, n)
			require.Len(t, got, len(want))
			var maxd float64
			for i := range want {
				maxd = math.Max(maxd, math.Abs(want[i]-float64(got[i])))
			}
			assert.Less(t, maxd, 2e-3, "max abs deviation from the float64 CPU reference")
		})
	}
}

// backendAlloc uploads vals to a new device buffer.
func backendAlloc(d backend.GPUDriver, vals []float32) (backend.DevicePtr, error) {
	return backend.AllocSlice(d, vals)
}

// refGemma4AudioTower is a plain float64 CPU implementation of the whole audio
// path, written straight from the model definition (dense causal band
// attention with an explicit relative-position term, no shift trick, no GEMM
// batching), used as the oracle for the GPU implementation.
func refGemma4AudioTower(t *testing.T, spec *Gemma4AudioSpec, w map[string][]float32, pcm []float32) ([]float64, int) {
	t.Helper()
	feats, nf := refGemma4AudioMel(pcm, 16000)
	require.Positive(t, nf)
	H, hd, heads := spec.HiddenDim, spec.HeadDim, spec.NumHeads
	eps := float64(spec.RMSNormEps)
	gc := float64(spec.GradClip)
	get := func(name string) []float64 {
		v, ok := w[name]
		require.True(t, ok, name)
		out := make([]float64, len(v))
		for i := range v {
			out[i] = float64(v[i])
		}
		return out
	}
	clampF := func(x, lo, hi float64) float64 { return math.Max(lo, math.Min(hi, x)) }

	// ---- conv stem: [rows][cols][channels] feature maps
	type fmap struct {
		h, w, c int
		d       []float64
	}
	conv := func(in fmap, wt []float64, outC int) fmap {
		oh, ow := (in.h+2-3)/2+1, (in.w+2-3)/2+1
		out := fmap{oh, ow, outC, make([]float64, oh*ow*outC)}
		for oc := 0; oc < outC; oc++ {
			for i := 0; i < oh; i++ {
				for j := 0; j < ow; j++ {
					var s float64
					for ic := 0; ic < in.c; ic++ {
						for dy := 0; dy < 3; dy++ {
							for dx := 0; dx < 3; dx++ {
								y, x := 2*i+dy-1, 2*j+dx-1
								if y < 0 || y >= in.h || x < 0 || x >= in.w {
									continue
								}
								s += wt[((oc*in.c+ic)*3+dy)*3+dx] * in.d[(y*in.w+x)*in.c+ic]
							}
						}
					}
					out.d[(i*ow+j)*outC+oc] = s
				}
			}
		}
		return out
	}
	lnRelu := func(m fmap, g []float64) {
		for p := 0; p < m.h*m.w; p++ {
			row := m.d[p*m.c : (p+1)*m.c]
			var mean float64
			for _, v := range row {
				mean += v
			}
			mean /= float64(m.c)
			var va float64
			for _, v := range row {
				va += (v - mean) * (v - mean)
			}
			va /= float64(m.c)
			for c := range row {
				row[c] = math.Max(0, (row[c]-mean)/math.Sqrt(va+eps)*g[c])
			}
		}
	}
	in0 := fmap{nf, Gemma4AudioMelBins, 1, make([]float64, len(feats))}
	for i, v := range feats {
		in0.d[i] = float64(v)
	}
	sub := "model.audio_tower.subsample_conv_projection."
	m0 := conv(in0, get(sub+"layer0.conv.weight"), spec.ConvChannels[0])
	lnRelu(m0, get(sub+"layer0.norm.weight"))
	m1 := conv(m0, get(sub+"layer1.conv.weight"), spec.ConvChannels[1])
	lnRelu(m1, get(sub+"layer1.norm.weight"))
	S := m1.h

	matmulT := func(x []float64, rows, k int, wt []float64, n int) []float64 { // x[rows,k] @ wt[n,k]^T
		out := make([]float64, rows*n)
		for r := 0; r < rows; r++ {
			for j := 0; j < n; j++ {
				var s float64
				for c := 0; c < k; c++ {
					s += x[r*k+c] * wt[j*k+c]
				}
				out[r*n+j] = s
			}
		}
		return out
	}
	rms := func(x []float64, rows, dim int, g []float64) []float64 {
		out := make([]float64, len(x))
		for r := 0; r < rows; r++ {
			var ss float64
			for c := 0; c < dim; c++ {
				ss += x[r*dim+c] * x[r*dim+c]
			}
			inv := 1 / math.Sqrt(ss/float64(dim)+eps)
			for c := 0; c < dim; c++ {
				out[r*dim+c] = x[r*dim+c] * inv * g[c]
			}
		}
		return out
	}
	clampAll := func(x []float64, lo, hi float64) []float64 {
		out := make([]float64, len(x))
		for i, v := range x {
			out[i] = clampF(v, lo, hi)
		}
		return out
	}
	scalar := func(name string) (float64, bool) {
		v, ok := w[name]
		if !ok || len(v) != 1 {
			return 0, false
		}
		return float64(v[0]), true
	}
	linear := func(x []float64, rows, k int, prefix string, n int) []float64 {
		if spec.UseClippedLinears {
			if lo, ok := scalar(prefix + ".input_min"); ok {
				hi, _ := scalar(prefix + ".input_max")
				x = clampAll(x, lo, hi)
			}
		}
		out := matmulT(x, rows, k, get(prefix+".linear.weight"), n)
		if spec.UseClippedLinears {
			if lo, ok := scalar(prefix + ".output_min"); ok {
				hi, _ := scalar(prefix + ".output_max")
				out = clampAll(out, lo, hi)
			}
		}
		return out
	}
	silu := func(x float64) float64 { return x / (1 + math.Exp(-x)) }

	h := matmulT(m1.d, S, m1.w*m1.c, get(sub+"input_proj_linear.weight"), H)
	nPos := (spec.ChunkSize+spec.ContextLeft-1)/2 + 1
	band := spec.ContextLeft - 1
	cap := float64(spec.LogitCap)

	posenc := make([]float64, nPos*H)
	for r := 0; r < nPos; r++ {
		pv := float64(nPos - 1 - r)
		for k := 0; k < H/2; k++ {
			ang := pv * math.Exp(-float64(k)*math.Log(10000.0)/math.Max(float64(H/2-1), 1))
			posenc[r*H+k] = math.Sin(ang)
			posenc[r*H+H/2+k] = math.Cos(ang)
		}
	}

	for l := 0; l < spec.NumLayers; l++ {
		lp := fmt.Sprintf("model.audio_tower.layers.%d.", l)
		ffn := func(h []float64, f string) []float64 {
			x := clampAll(h, -gc, gc)
			x = rms(x, S, H, get(lp+f+"pre_layer_norm.weight"))
			x = linear(x, S, H, lp+f+"ffw_layer_1", spec.IntermediateSize)
			for i := range x {
				x[i] = silu(x[i])
			}
			x = linear(x, S, spec.IntermediateSize, lp+f+"ffw_layer_2", H)
			x = clampAll(x, -gc, gc)
			x = rms(x, S, H, get(lp+f+"post_layer_norm.weight"))
			out := make([]float64, len(h))
			for i := range h {
				out[i] = h[i] + float64(spec.ResidualWeight)*x[i]
			}
			return out
		}
		h = ffn(h, "feed_forward1.")

		// attention
		x := rms(clampAll(h, -gc, gc), S, H, get(lp+"norm_pre_attn.weight"))
		q := linear(x, S, H, lp+"self_attn.q_proj", H)
		k := linear(x, S, H, lp+"self_attn.k_proj", H)
		v := linear(x, S, H, lp+"self_attn.v_proj", H)
		pd := get(lp + "self_attn.per_dim_scale")
		qScale := math.Pow(float64(hd), -0.5) / math.Log(2)
		kScale := math.Log(1+math.E) / math.Log(2)
		for r := 0; r < S; r++ {
			for hh := 0; hh < heads; hh++ {
				for d := 0; d < hd; d++ {
					q[r*H+hh*hd+d] *= qScale * math.Log1p(math.Exp(pd[d]))
				}
			}
		}
		for i := range k {
			k[i] *= kScale
		}
		R := matmulT(posenc, nPos, H, get(lp+"self_attn.relative_k_proj.weight"), H) // R[p] for position value nPos-1-p
		ctx := make([]float64, S*H)
		for hh := 0; hh < heads; hh++ {
			for i := 0; i < S; i++ {
				var sc []float64
				var js []int
				for j := i; j >= 0 && i-j < band; j-- {
					var s float64
					for d := 0; d < hd; d++ {
						s += q[i*H+hh*hd+d] * (k[j*H+hh*hd+d] + R[(nPos-1-(i-j))*H+hh*hd+d])
					}
					sc = append(sc, cap*math.Tanh(s/cap))
					js = append(js, j)
				}
				mx := sc[0]
				for _, s := range sc {
					mx = math.Max(mx, s)
				}
				var den float64
				for idx := range sc {
					sc[idx] = math.Exp(sc[idx] - mx)
					den += sc[idx]
				}
				for idx, j := range js {
					for d := 0; d < hd; d++ {
						ctx[i*H+hh*hd+d] += sc[idx] / den * v[j*H+hh*hd+d]
					}
				}
			}
		}
		o := linear(ctx, S, H, lp+"self_attn.post", H)
		o = rms(clampAll(o, -gc, gc), S, H, get(lp+"norm_post_attn.weight"))
		for i := range h {
			h[i] += o[i]
		}

		// light conv module
		res := h
		x = rms(h, S, H, get(lp+"lconv1d.pre_layer_norm.weight"))
		ls := lp + "lconv1d.linear_start"
		xin := x
		if spec.UseClippedLinears {
			if lo, ok := scalar(ls + ".input_min"); ok {
				hi, _ := scalar(ls + ".input_max")
				xin = clampAll(x, lo, hi)
			}
		}
		both := matmulT(xin, S, H, get(ls+".linear.weight"), 2*H)
		if spec.UseClippedLinears {
			if lo, ok := scalar(ls + ".output_min"); ok {
				hi, _ := scalar(ls + ".output_max")
				both = clampAll(both, lo, hi)
			}
		}
		glu := make([]float64, S*H)
		for r := 0; r < S; r++ {
			for c := 0; c < H; c++ {
				glu[r*H+c] = both[r*2*H+c] / (1 + math.Exp(-both[r*2*H+H+c]))
			}
		}
		dw := get(lp + "lconv1d.depthwise_conv1d.weight")
		K := spec.ConvKernelSize
		cv := make([]float64, S*H)
		for r := 0; r < S; r++ {
			for c := 0; c < H; c++ {
				var s float64
				for tap := 0; tap < K; tap++ {
					if src := r + tap - (K - 1); src >= 0 {
						s += dw[c*K+tap] * glu[src*H+c]
					}
				}
				cv[r*H+c] = s
			}
		}
		cv = rms(clampAll(cv, -gc, gc), S, H, get(lp+"lconv1d.conv_norm.weight"))
		for i := range cv {
			cv[i] = silu(cv[i])
		}
		cv = linear(cv, S, H, lp+"lconv1d.linear_end", H)
		h = make([]float64, len(res))
		for i := range res {
			h[i] = res[i] + cv[i]
		}

		h = ffn(h, "feed_forward2.")
		h = rms(clampAll(h, -gc, gc), S, H, get(lp+"norm_out.weight"))
	}

	O := spec.OutputDim
	out := matmulT(h, S, H, get("model.audio_tower.output_proj.weight"), O)
	bias := get("model.audio_tower.output_proj.bias")
	for r := 0; r < S; r++ {
		for c := 0; c < O; c++ {
			out[r*O+c] += bias[c]
		}
	}
	ones := make([]float64, O)
	for i := range ones {
		ones[i] = 1
	}
	out = rms(out, S, O, ones)
	return matmulT(out, S, O, get("model.embed_audio.embedding_projection.weight"), spec.LLMHiddenDim), S
}

// TestGemma4AudioEncoder_tablesMatchHostOracle: the front-end tables the encoder builds with the device table ops equal the host
// float64 originals (cpu platform: bit for bit).
func TestGemma4AudioEncoder_tablesMatchHostOracle(t *testing.T) {
	h := newAudioHarness(t, false, nil)
	enc, env := h.enc, h.env
	read := func(p backend.DevicePtr, n int) []float32 {
		out := make([]float32, n)
		require.NoError(t, backend.ReadSlice(env.G.Driver, p, out))
		return out
	}
	hidden := enc.spec.HiddenDim
	nPos := enc.numRelPositions()
	assert.Equal(t, gemma4PosEncOracle(nPos, hidden), read(enc.posenc, nPos*hidden), "positional table")
	cosB, sinB := gemma4AudioDFTBasis()
	assert.Equal(t, cosB, read(enc.melCos, len(cosB)), "DFT cos basis")
	assert.Equal(t, sinB, read(enc.melSin, len(sinB)), "DFT sin basis")
	assert.Equal(t, gemma4AudioMelBankT(), read(enc.melBank, Gemma4AudioMelBins*gemma4AudioBins), "mel bank")
}

func TestGemma4AudioRows(t *testing.T) {
	t.Run("counts without the weights of a tower", func(t *testing.T) {
		assert.Equal(t, 25, gemma4AudioRows(16000, 16000))
		assert.Equal(t, 13, gemma4AudioRows(24000, 48000))
		assert.Zero(t, gemma4AudioRows(0, 16000))
	})
}
