package tts

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode"

	"github.com/siherrmann/modelrunner/core/media/text"
)

// The model is trained on single sentences, so anything longer is split
// on sentence boundaries and regrouped into chunks that fit within
// MaxTokensPerChunk. Splitting in TOKEN space rather than on the raw
// string is what the reference does, and it matters: the chunk size
// limit is a token budget, and a boundary found in characters can land
// mid-piece.

// tokensPerSecondEstimate and genSecondsPadding size the generation
// budget: roughly three SentencePiece tokens per second of speech, plus
// two seconds of slack. Taken from the reference
// (TTSModel._TOKENS_PER_SECOND_ESTIMATE / _GEN_SECONDS_PADDING). The
// budget is a cap, not a target -- generation normally stops on the
// model's own end-of-speech signal well before it.

// TODO: add comment
func prepareText(s string) (string, int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return "", 0, fmt.Errorf("tts: nothing to speak")
	}
	s = strings.ReplaceAll(s, "\n", " ")
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "  ", " ")

	framesAfterEOS := 1
	if len(strings.Fields(s)) <= 4 {
		framesAfterEOS = 3
	}

	r := []rune(s)
	if !unicode.IsUpper(r[0]) {
		r[0] = unicode.ToUpper(r[0])
		s = string(r)
	}
	if last := r[len(r)-1]; unicode.IsLetter(last) || unicode.IsDigit(last) {
		s += "."
	}
	return s, framesAfterEOS, nil
}

// TODO: add comment
func maxGenFrames(cfg Config, tokenCount int) int {
	const tokensPerSecondEstimate = 3.0
	const genSecondsPadding = 2.0
	secs := float64(tokenCount)/tokensPerSecondEstimate + genSecondsPadding
	return int(math.Ceil(secs * cfg.FrameRate))
}

// TODO: add comment
func splitIntoChunks(tok *text.UnigramTokenizer, s string, maxTokens int) ([]string, error) {
	prepared, _, err := prepareText(s)
	if err != nil {
		return nil, err
	}
	ids, err := tok.Encode(prepared, false, false)
	if err != nil {
		return nil, err
	}

	sentenceEnders, err := boundaryTokens(tok, ".!...?")
	if err != nil {
		return nil, err
	}
	segments := segmentsFromBoundaries(tok, ids, findBoundaries(ids, sentenceEnders, tok, true))

	clauseEnders, err := boundaryTokens(tok, ",;:")
	if err != nil {
		return nil, err
	}
	var refined []segment
	for _, seg := range segments {
		if seg.n <= maxTokens {
			refined = append(refined, seg)
			continue
		}
		subIDs, err := tok.Encode(strings.TrimSpace(seg.text), false, false)
		if err != nil {
			return nil, err
		}
		sub := segmentsFromBoundaries(tok, subIDs, findBoundaries(subIDs, clauseEnders, tok, false))
		if len(sub) > 1 {
			refined = append(refined, sub...)
		} else {
			refined = append(refined, seg)
		}
	}

	var chunks []string
	var cur string
	curN := 0
	for _, seg := range refined {
		if cur == "" {
			cur, curN = seg.text, seg.n
			continue
		}
		if curN+seg.n > maxTokens {
			chunks = append(chunks, strings.TrimSpace(cur))
			cur, curN = seg.text, seg.n
			continue
		}
		cur += " " + seg.text
		curN += seg.n
	}
	if strings.TrimSpace(cur) != "" {
		chunks = append(chunks, strings.TrimSpace(cur))
	}
	return chunks, nil
}

type segment struct {
	n    int
	text string
}

// TODO: add comment
func boundaryTokens(tok *text.UnigramTokenizer, punct string) ([]int32, error) {
	ids, err := tok.Encode(punct, false, false)
	if err != nil {
		return nil, err
	}
	if len(ids) <= 1 {
		return nil, nil
	}
	return ids[1:], nil
}

// TODO: add comment
func findBoundaries(ids []int32, boundary []int32, tok *text.UnigramTokenizer, skipDecimalPeriods bool) []int {
	set := make(map[int32]bool, len(boundary))
	for _, b := range boundary {
		set[b] = true
	}
	indices := []int{0}
	prevWasBoundary := false
	for i, id := range ids {
		if set[id] {
			prevWasBoundary = true
			continue
		}
		if prevWasBoundary {
			if skipDecimalPeriods && isDecimalBoundary(tok, ids, i) {
				prevWasBoundary = false
				continue
			}
			indices = append(indices, i)
		}
		prevWasBoundary = false
	}
	return append(indices, len(ids))
}

func isDecimalBoundary(tok *text.UnigramTokenizer, ids []int32, at int) bool {
	// decodePieces trims the suffix leading space, so check the raw piece: a
	// word-start marker means whitespace follows the dot ("3. 5"), not a decimal.
	if at < len(ids) && strings.HasPrefix(tok.LookupID(ids[at]), "▁") {
		return false
	}
	prefix := decodePieces(tok, ids[:at])
	suffix := decodePieces(tok, ids[at:])
	if len(prefix) < 2 || suffix == "" {
		return false
	}
	pr := []rune(prefix)
	return pr[len(pr)-1] == '.' && unicode.IsDigit(pr[len(pr)-2]) && unicode.IsDigit([]rune(suffix)[0])
}

func segmentsFromBoundaries(tok *text.UnigramTokenizer, ids []int32, bounds []int) []segment {
	var out []segment
	for i := 0; i+1 < len(bounds); i++ {
		start, end := bounds[i], bounds[i+1]
		out = append(out, segment{n: end - start, text: decodePieces(tok, ids[start:end])})
	}
	return out
}

// TODO: add comment
func decodePieces(tok *text.UnigramTokenizer, ids []int32) string {
	var sb strings.Builder
	var pending []byte
	flush := func() {
		if len(pending) > 0 {
			sb.Write(pending)
			pending = pending[:0]
		}
	}
	for _, id := range ids {
		p := tok.LookupID(id)
		if b, ok := parseBytePiece(p); ok {
			pending = append(pending, b)
			continue
		}
		flush()
		sb.WriteString(strings.ReplaceAll(p, "▁", " "))
	}
	flush()
	return strings.TrimPrefix(sb.String(), " ")
}

func parseBytePiece(p string) (byte, bool) {
	if len(p) != 6 || !strings.HasPrefix(p, "<0x") || !strings.HasSuffix(p, ">") {
		return 0, false
	}
	v, err := strconv.ParseUint(p[3:5], 16, 8)
	if err != nil {
		return 0, false
	}
	return byte(v), true
}
