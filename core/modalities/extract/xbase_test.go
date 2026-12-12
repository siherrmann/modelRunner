package extract

// W34: PyTorch parity of the gliner-x-base port (mT5 encoder + GLiNER heads) on the CPU platform and on ROCm. The reference is the
// real `gliner` package in the torchref container (gpuer/tests/torchref/xbase_ref.py, checkpoint bind-mounted at /models); there is
// no Python on the host. Per text it compares: the prompt token ids (exact; tokenizer + prompt construction), the encoder output,
// the span probabilities sigmoid(logits) [words, 12, labels] and the decoded entities (threshold + greedy flat NMS).
//
//   cd modelrunner && go test -timeout 900s -run TestTorchXBase -v ./modalities/extract

import (
	"fmt"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/torchref"
)

const xbaseRefScript = `
import protocol, numpy as np
import xbase_ref as X
t, p, _ = protocol.load()
m = X.load_xbase("/tmp/xb")
out = {}
for i, (tx, lb) in enumerate(zip(p["texts"], p["labels"])):
    r = X.run_text(m, tx, lb, p["threshold"])
    out["ids%d" % i] = r["ids"]
    out["hid%d" % i] = r["hidden"]
    out["logit%d" % i] = r["logits"]
    out["ents%d" % i] = r["ents"]
    out["nwords%d" % i] = np.array([len(r["words"])], dtype="f4")
tk = m.data_processor.transformer_tokenizer
W = p["words"]
arr = -np.ones((len(W), 64), dtype="f4")
for j, w in enumerate(W):
    ids = tk([w], is_split_into_words=True, add_special_tokens=False)["input_ids"]
    arr[j, :len(ids)] = ids[:64]
out["wordids"] = arr
protocol.save(**out)
`

// xbaseTexts: German and English prose, German law text, hyphen/underscore words, umlauts, emoji and CJK (tokenizer edge cases),
// and one long text (> 128 tokens: the relative-position bias saturates).
func xbaseTexts() (texts []string, labels [][]string) {
	en := []string{"person", "organization", "location", "date", "law or legal norm", "software or technology", "concept or term"}
	de := []string{"Person", "Organisation", "Ort", "Datum", "Gesetz oder Rechtsnorm", "Rechtsbegriff", "Fachbegriff"}
	add := func(t string, l []string) {
		texts = append(texts, t)
		labels = append(labels, l)
	}
	add("Angela Merkel visited the European Central Bank in Frankfurt on 3 March 2019 to discuss the euro.", en)
	add("The KV-store shader of gpuer treats a non-circular write as a no-op; Ryan et al. (2015) reported silent engrams in Science.", en)
	add("Der Käufer zahlt gemäß § 433 BGB den Kaufpreis an Angela Merkel in Berlin; die Zwangsverwaltung ruht.", de)
	add("Wer fremde Geschäfte besorgt, ist verpflichtet, dem Geschäftsherrn Rechenschaft abzulegen (§ 666 BGB). Überschüsse sind herauszugeben.", de)
	add("Ünïcödé wörds, a_b-c snake_case 3.14 😀 日本語のテキスト and 📏 emoji ‒ dash “quotes” Straße Œuvre.", en)
	add("Die Mietsache ist dem Mieter in einem zum vertragsgemäßen Gebrauch geeigneten Zustand zu überlassen.", de)
	long := strings.Repeat("The ring buffer of the sliding-window cache keeps the most recent tokens while the Gemma-4 model on ROCm reads them back through the graph builder. ", 14)
	add(long, en)
	longDE := strings.Repeat("Der Mieter hat die Miete zu entrichten, und der Vermieter schuldet die Überlassung der Mietsache gemäß § 535 BGB in Berlin. ", 11)
	add(longDE, de)
	return
}

func xbaseWordList(texts []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, t := range texts {
		for _, w := range splitWords(t) {
			if !seen[w] {
				seen[w] = true
				out = append(out, w)
			}
		}
	}
	for _, w := range []string{"legal", "concept", "Gesetz", "日本語のテキスト", "😀", "📏", "ŒŒ", "​", "á", "ǅ", "ﬁnal", "①", "x²", "😀😀😀", "😀a😀", "a😀", "😀📏日"} {
		if !seen[w] {
			seen[w] = true
			out = append(out, w)
		}
	}
	return out
}

func sigmoid32(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

func TestTorchXBaseParity(t *testing.T) {
	dir := requireXBase(t)
	env := torchref.Shared(t)
	env.RequireModules(t, "gliner", "transformers", "sentencepiece", "safetensors")
	texts, labels := xbaseTexts()
	words := xbaseWordList(texts)
	const thr = 0.45
	res := env.Run(t, xbaseRefScript, map[string]any{"texts": texts, "labels": labels, "threshold": thr, "words": words}, nil)

	for _, plat := range goldPlatforms(t) {
		t.Run(plat.String(), func(t *testing.T) {
			p := NewExtractPipeline(plat, dir)
			defer p.Close()
			require.NoError(t, p.Load())
			g := p.gln
			require.NoError(t, g.initBatch())
			f16 := g.fast.rt.wType == backend.QUANT_FP_16

			// tokenizer: word by word against the Hugging Face fast tokenizer
			wid := res["wordids"]
			bad := 0
			for j, w := range words {
				ids, err := g.bb.tokenizeRaw(w)
				require.NoError(t, err)
				var want []int32
				for _, v := range wid.Data[j*64 : (j+1)*64] {
					if v >= 0 {
						want = append(want, int32(v))
					}
				}
				if fmt.Sprint(ids) != fmt.Sprint(want) {
					bad++
					t.Logf("tokenizer mismatch for %q: go %v python %v", w, ids, want)
				}
			}
			t.Logf("tokenizer: %d words, %d mismatches", len(words), bad)
			require.Zero(t, bad, "word tokenisation differs from the Hugging Face tokenizer")

			for i, text := range texts {
				i, text, lb := i, text, labels[i]
				t.Run(fmt.Sprintf("text%d", i), func(t *testing.T) {
					labelIDs := make([][]int32, len(lb))
					for k, l := range lb {
						ids, err := g.bb.tokenizeRaw(l)
						require.NoError(t, err)
						labelIDs[k] = ids
					}
					ids, _, gw, err := g.buildPromptCached(text, labelIDs)
					require.NoError(t, err)
					wantIDs := res[fmt.Sprintf("ids%d", i)].Data
					got := make([]float32, len(ids))
					for k, v := range ids {
						got[k] = float32(v)
					}
					require.Equal(t, wantIDs, got, "prompt token ids")
					require.Equal(t, int(res[fmt.Sprintf("nwords%d", i)].Data[0]), len(gw), "word count")

					// encoder output
					T := len(ids)
					hid, err := encoderHiddenForTest(g.fast.rt, g.fast.enc, ids, []int{T})
					require.NoError(t, err)
					g.fast.rt.release()
					hr := res[fmt.Sprintf("hid%d", i)]
					rel := 3e-4
					if f16 {
						rel = 5e-3
					}
					closeTo(t, hid, hr.Data, rel, "encoder output")

					// span probabilities and entities
					var probs []float32
					g.probHook = func(seq int, pr []float32, nw int) { probs = append([]float32(nil), pr...) }
					ents, _, err := g.ExtractEntitiesMany([]string{text}, lb, thr, BatchOptions{})
					g.probHook = nil
					require.NoError(t, err)
					lr := res[fmt.Sprintf("logit%d", i)]
					want := make([]float32, len(lr.Data))
					for k, v := range lr.Data {
						want[k] = sigmoid32(v)
					}
					tol := 2e-5
					if f16 {
						tol = 1e-3
					}
					require.Equal(t, len(want), len(probs), "probability count")
					var worst float64
					nwd, mw, nl := len(gw), 12, len(lb)
					for w := 0; w < nwd; w++ {
						for width := 0; width < mw && w+width < nwd; width++ { // spans past the last word are masked out by gliner
							for c := 0; c < nl; c++ {
								k := (w*mw+width)*nl + c
								worst = math.Max(worst, math.Abs(float64(want[k]-probs[k])))
							}
						}
					}
					t.Logf("span probabilities: %d values, worst abs diff %.3g (tol %.3g)", len(want), worst, tol)
					require.LessOrEqual(t, worst, tol)

					er := res[fmt.Sprintf("ents%d", i)]
					type key struct{ s, e, l int }
					wantE := map[key]float32{}
					for k := 0; k+3 < len(er.Data); k += 4 {
						wantE[key{int(er.Data[k]), int(er.Data[k+1]), int(er.Data[k+2])}] = er.Data[k+3]
					}
					labIdx := map[string]int{}
					for k, l := range lb {
						labIdx[l] = k
					}
					gotE := map[key]float32{}
					for _, e := range ents[0] {
						gotE[key{e.Start, e.End, labIdx[e.Label]}] = e.Score
					}
					// a score within the fp16 noise of the threshold may fall on either side
					edge := float32(0)
					if f16 {
						edge = 4e-3
					}
					for k, s := range wantE {
						gs, ok := gotE[k]
						if !ok {
							require.LessOrEqual(t, s, float32(thr)+edge, "entity %v missing in Go (python score %.4f)", k, s)
							continue
						}
						require.InDelta(t, s, gs, float64(tol)*2, "entity %v score", k)
					}
					for k, s := range gotE {
						if _, ok := wantE[k]; !ok {
							require.LessOrEqual(t, s, float32(thr)+edge, "entity %v only in Go (score %.4f)", k, s)
						}
					}
					t.Logf("entities: python %d, go %d", len(wantE), len(gotE))
				})
			}
		})
	}
	_ = gpuer.PLATFORM_CPU
}

// TestTorchT5Bucket compares the relative-position bucketing of the loader (float32 emulation) with the Hugging Face
// implementation over every distance the bias table covers.
func TestTorchT5Bucket(t *testing.T) {
	env := torchref.Shared(t)
	env.RequireModules(t, "transformers")
	res := env.Run(t, `
import protocol, numpy as np, torch
from transformers.models.t5.modeling_t5 import T5Attention
_, p, _ = protocol.load()
D = p["D"]
rel = torch.arange(-D - 300, D + 301)
b = T5Attention._relative_position_bucket(rel, bidirectional=True, num_buckets=p["buckets"], max_distance=p["D"])
protocol.save(b=b.numpy().astype("f4"))
`, map[string]any{"D": 128, "buckets": 32}, nil)
	for i, v := range res["b"].Data {
		d := i - 128 - 300
		require.Equal(t, int32(v), t5RelativeBucket(d, 32, 128), "distance %d", d)
	}
}

// TestTorchRelBiasAttention: the RelBiasAttentionPacked operation against transformers' T5Attention (random weights, bidirectional
// relative-position bias) on every available platform; a 300-token sequence exercises distances beyond the bucket saturation.
func TestTorchRelBiasAttention(t *testing.T) {
	env := torchref.Shared(t)
	env.RequireModules(t, "transformers")
	forEachPlatform(t, func(t *testing.T, p testPlatform) {
		const H, heads, hd, buckets, maxDist = 256, 4, 64, 32, 128
		lens := []int{5, 19, 300, 1, 64}
		W := 0
		for _, l := range lens {
			W += l
		}
		r := rand.New(rand.NewSource(11))
		x := randVec(r, W*H, 1)
		res := env.Run(t, `
import torch, protocol
from transformers import T5Config
from transformers.models.t5.modeling_t5 import T5Attention
t, p, _ = protocol.load()
torch.manual_seed(3)
cfg = T5Config(d_model=p["H"], d_kv=p["hd"], num_heads=p["heads"], relative_attention_num_buckets=p["buckets"], relative_attention_max_distance=p["maxDist"], is_decoder=False)
sa = T5Attention(cfg, has_relative_attention_bias=True).eval()
with torch.no_grad():
    for q in sa.parameters(): q.normal_(0, 0.1)
x = torch.from_numpy(t["x"])
outs, qs, ks, vs, o = [], [], [], [], 0
with torch.no_grad():
    for L in p["lens"]:
        xs = x[o:o + L].unsqueeze(0)
        bias = sa.compute_bias(L, L)
        r_ = sa(xs, position_bias=bias)
        outs.append(r_[0][0])
        qs.append(sa.q(xs)[0]); ks.append(sa.k(xs)[0]); vs.append(sa.v(xs)[0])
        # attention output before the o projection = o^-1 is not needed: compare after applying o to the kernel output below
        o += L
    D = p["maxDist"]
    d = torch.arange(-D, D + 1)
    bk = T5Attention._relative_position_bucket(d, bidirectional=True, num_buckets=p["buckets"], max_distance=D)
    tab = sa.relative_attention_bias.weight[bk]          # [2D+1, heads]
    wo = sa.o.weight
protocol.save(out=torch.cat(outs).numpy(), q=torch.cat(qs).numpy(), k=torch.cat(ks).numpy(), v=torch.cat(vs).numpy(), tab=tab.detach().numpy(), wo=wo.detach().numpy())
`, map[string]any{"H": H, "hd": hd, "heads": heads, "buckets": buckets, "maxDist": maxDist, "lens": lens}, map[string]torchref.Tensor{"x": torchref.T(x, W, H)})
		up := func(n string) backend.DevicePtr { d, _ := uploadFloat32(p.drv, res[n].Data); return d }
		dq, dk, dv, dtab, dwo := up("q"), up("k"), up("v"), up("tab"), up("wo")
		do, err := p.drv.Alloc(int64(W*H) * 4)
		require.NoError(t, err)
		lay, err := p.rt.layout(lens)
		require.NoError(t, err)
		require.NoError(t, p.eng.RelBiasAttentionPacked(p.ctx, dq, dk, dv, dtab, do, lay, heads, hd, maxDist, 1))
		// T5Attention applies the o projection: do the same with the packed GEMM
		dfin, err := p.drv.Alloc(int64(W*H) * 4)
		require.NoError(t, err)
		require.NoError(t, p.rt.gemm(do, dwo, dfin, W, H, H))
		require.NoError(t, p.rt.sync())
		got, _ := downloadFloat32(p.drv, dfin, W*H)
		closeTo(t, got, res["out"].Data, p.tol(2e-4, 6e-3), p.name+" RelBiasAttentionPacked + o projection vs transformers T5Attention")
		p.rt.release()
	})
}
