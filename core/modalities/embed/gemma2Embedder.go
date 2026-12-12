package embed

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"

	"github.com/siherrmann/modelrunner/core/media/image"
	"github.com/siherrmann/modelrunner/core/media/text"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
)

// EmbedItem is one embedding input for EmbeddingGemma 2: text, code, images and
// audio, freely interleaved, producing a single vector. Text may contain
// <|image|> and <|audio|> placeholders that are filled, in order, from Images
// and Audio; media without a placeholder is appended after the text (images
// first, then audio), as the HF processor does for media-only inputs.
//
// Task prefixes ("task: search result | query: ", "title: none | text: ", ...)
// are part of Text; see the Prefix* constants.
type EmbedItem struct {
	Text            string
	Images          []*image.ImageTensor
	Audio           [][]float32 // mono PCM clips
	AudioSampleRate int         // sample rate of Audio, 0 = 16000
}

// Task prefixes of EmbeddingGemma 2 (text inputs only; media takes none).
const (
	PrefixSearchQuery     = "task: search result | query: "
	PrefixDocument        = "title: none | text: "
	PrefixQuestion        = "task: question answering | query: "
	PrefixFactChecking    = "task: fact checking | query: "
	PrefixCodeRetrieval   = "task: code retrieval | query: "
	PrefixClassification  = "task: classification | query: "
	PrefixClustering      = "task: clustering | query: "
	PrefixSentenceSimilar = "task: sentence similarity | query: "
)

// DocumentPrefix returns the document prefix with a title ("title: T | text: ").
func DocumentPrefix(title string) string {
	if title == "" {
		title = "none"
	}
	return "title: " + title + " | text: "
}

const (
	gemma2Placeholder = "<|image|>"
	gemma2AudioHolder = "<|audio|>"
)

// gemma2Embedder runs EmbeddingGemma 2 end to end on one GPU context. The
// vision and audio towers are loaded lazily on first use.
type gemma2Embedder struct {
	ck     *gemma2Checkpoint
	g      *gpuer.Gpuer
	stream backend.Stream
	tok    *text.BPETokenizer

	txt    *gemma2Text
	batch  *gemma2Batch
	vision *gemma2Vision
	audio  *gemma2Audio
}

func newGemma2Embedder(g *gpuer.Gpuer, dir string) (*gemma2Embedder, error) {
	ck, err := openGemma2Checkpoint(dir)
	if err != nil {
		return nil, err
	}
	tok, err := llm.LoadTokenizerFromJSON(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		ck.Close()
		return nil, fmt.Errorf("embed: load tokenizer: %w", err)
	}
	stream, err := g.Driver.CreateStream()
	if err != nil {
		ck.Close()
		return nil, err
	}
	txt, err := newGemma2Text(ck, g.Driver, g.Engine, stream)
	if err != nil {
		ck.Close()
		return nil, err
	}
	return &gemma2Embedder{ck: ck, g: g, stream: stream, tok: tok, txt: txt}, nil
}

func (e *gemma2Embedder) Close() {
	if e.batch != nil {
		e.batch.Close()
		e.batch = nil
	}
	if e.vision != nil {
		e.vision.Close()
	}
	if e.audio != nil {
		e.audio.Close()
	}
	if e.txt != nil {
		e.txt.Close()
	}
	if e.ck != nil {
		e.ck.Close()
	}
}

func (e *gemma2Embedder) visionTower() (*gemma2Vision, error) {
	if e.vision == nil {
		if e.ck.Cfg.Vision == nil {
			return nil, fmt.Errorf("embed: checkpoint has no vision tower")
		}
		v, err := newGemma2Vision(e.ck, e.g.Driver, e.g.Engine, e.stream)
		if err != nil {
			return nil, err
		}
		e.vision = v
	}
	return e.vision, nil
}

func (e *gemma2Embedder) audioTower() (*gemma2Audio, error) {
	if e.audio == nil {
		if e.ck.Cfg.Audio == nil {
			return nil, fmt.Errorf("embed: checkpoint has no audio tower")
		}
		a, err := newGemma2Audio(e.ck, e.g.Driver, e.g.Engine, e.stream)
		if err != nil {
			return nil, err
		}
		e.audio = a
	}
	return e.audio, nil
}

// mediaSpan is a run of soft-token rows in the token sequence that a media
// tower fills in.
type mediaSpan struct {
	audio bool
	index int // into Images / Audio
	start int
	n     int
}

// buildIDs tokenizes the item into the id sequence the model sees (BOS, text
// pieces, <boi>/<boa> + soft-token placeholders + <eoi>/<eoa>, EOS) and
// returns the media spans to fill.
func (e *gemma2Embedder) buildIDs(item EmbedItem) ([]int32, []mediaSpan, error) {
	cfg := &e.ck.Cfg
	sr := item.AudioSampleRate
	if sr == 0 {
		sr = 16000
	}
	body := item.Text
	// media without a placeholder is appended after the text
	if strings.Count(body, gemma2Placeholder) < len(item.Images) {
		pad := make([]string, len(item.Images)-strings.Count(body, gemma2Placeholder))
		for i := range pad {
			pad[i] = gemma2Placeholder
		}
		body = strings.TrimSpace(body + " " + strings.Join(pad, " "))
	}
	if strings.Count(body, gemma2AudioHolder) < len(item.Audio) {
		pad := make([]string, len(item.Audio)-strings.Count(body, gemma2AudioHolder))
		for i := range pad {
			pad[i] = gemma2AudioHolder
		}
		body = strings.TrimSpace(body + " " + strings.Join(pad, " "))
	}
	if strings.Contains(body, "<|video|>") {
		return nil, nil, fmt.Errorf("embed: video placeholders are not supported")
	}

	ids := []int32{int32(cfg.Text.BOSTokenID)}
	var spans []mediaSpan
	imgIdx, audIdx := 0, 0
	for len(body) > 0 {
		iImg, iAud := strings.Index(body, gemma2Placeholder), strings.Index(body, gemma2AudioHolder)
		next, isAudio := iImg, false
		if iImg < 0 || (iAud >= 0 && iAud < iImg) {
			next, isAudio = iAud, true
		}
		if next < 0 {
			next = len(body)
		}
		if piece := body[:next]; piece != "" {
			// The Gemma tokenizer adds no dummy-space prefix. This tokenizer
			// adds one unless the text follows a special token, so encode
			// the piece behind a <bos> token and drop that token again.
			enc, err := e.tok.Encode("<bos>"+piece, false, true)
			if err != nil {
				return nil, nil, err
			}
			ids = append(ids, enc[1:]...)
		}
		if next == len(body) {
			break
		}
		if isAudio {
			if audIdx >= len(item.Audio) {
				return nil, nil, fmt.Errorf("embed: more <|audio|> placeholders than audio clips")
			}
			tower, err := e.audioTower()
			if err != nil {
				return nil, nil, err
			}
			n := tower.NumSoftTokens(len(item.Audio[audIdx]), sr)
			ids = append(ids, int32(cfg.BOATokenID))
			spans = append(spans, mediaSpan{audio: true, index: audIdx, start: len(ids), n: n})
			for i := 0; i < n; i++ {
				ids = append(ids, int32(cfg.AudioTokenID))
			}
			ids = append(ids, int32(cfg.EOATokenID))
			audIdx++
			body = body[next+len(gemma2AudioHolder):]
		} else {
			if imgIdx >= len(item.Images) {
				return nil, nil, fmt.Errorf("embed: more <|image|> placeholders than images")
			}
			tower, err := e.visionTower()
			if err != nil {
				return nil, nil, err
			}
			img := item.Images[imgIdx]
			n := tower.NumSoftTokens(img.Height, img.Width)
			ids = append(ids, int32(cfg.BOITokenID))
			spans = append(spans, mediaSpan{index: imgIdx, start: len(ids), n: n})
			for i := 0; i < n; i++ {
				ids = append(ids, int32(cfg.ImageTokenID))
			}
			ids = append(ids, int32(cfg.EOITokenID))
			imgIdx++
			body = body[next+len(gemma2Placeholder):]
		}
	}
	ids = append(ids, int32(cfg.Text.EOSTokenID))
	return ids, spans, nil
}

// batcher returns the batched forward, creating it on first use (it needs the platform's kernels and casts the
// weights once). An unsupported platform is an error here, never a slower path.
func (e *gemma2Embedder) batcher() (*gemma2Batch, error) {
	if e.batch == nil {
		b, err := newGemma2Batch(e)
		if err != nil {
			return nil, err
		}
		e.batch = b
	}
	return e.batch, nil
}

// EmbedBatch embeds items through the batched, packed forward (length-sorted, padding-free, de-duplicated); one
// L2-normalized vector per item, in order. maxTokens is the packed batch size (0 = default).
func (e *gemma2Embedder) EmbedBatch(ctx context.Context, items []EmbedItem, maxTokens int) ([][]float32, BatchStats, error) {
	b, err := e.batcher()
	if err != nil {
		return nil, BatchStats{}, err
	}
	return b.embedItems(ctx, items, maxTokens)
}

// Embed returns the L2-normalized embedding of one item (a batch of one).
func (e *gemma2Embedder) Embed(item EmbedItem) ([]float32, error) {
	out, _, err := e.EmbedBatch(context.Background(), []EmbedItem{item}, 0)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}
