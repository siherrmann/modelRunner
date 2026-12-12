package vlm

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	mediaimage "github.com/siherrmann/modelrunner/core/media/image"
)

// fakeEncode maps each rune to its code point, a trivial deterministic tokenizer.
func fakeEncode(s string) ([]int32, error) {
	out := make([]int32, 0, len(s))
	for _, r := range s {
		out = append(out, int32(r))
	}
	return out, nil
}

// patched builds a PatchedImage with the given pre-merge grid.
func patched(gridH, gridW int) *mediaimage.PatchedImage {
	return &mediaimage.PatchedImage{GridT: 1, GridH: gridH, GridW: gridW, MergeSize: 2}
}

func TestDefaultQwen25VLSpecialTokens(t *testing.T) {
	tok := DefaultQwen25VLSpecialTokens()
	assert.Equal(t, int32(151652), tok.VisionStart)
	assert.Equal(t, int32(151653), tok.VisionEnd)
	assert.Equal(t, int32(151655), tok.ImagePad)
	assert.Equal(t, int32(151644), tok.ImStart)
	assert.Equal(t, int32(151645), tok.ImEnd)
	assert.Equal(t, DefaultQwen25VLMRoPEConfig().ImageTokenID, tok.ImagePad, "pad token must agree with the M-RoPE config")
	assert.Equal(t, DefaultQwen25VLMRoPEConfig().VisionStartTokenID, tok.VisionStart)
}

func TestVisionBlockTokens(t *testing.T) {
	tok := DefaultQwen25VLSpecialTokens()

	t.Run("run length matches merged grid", func(t *testing.T) {
		img := patched(38, 58)
		got, err := VisionBlockTokens(img, tok)
		require.NoError(t, err)
		require.Len(t, got, 551+2)
		assert.Equal(t, tok.VisionStart, got[0])
		assert.Equal(t, tok.VisionEnd, got[len(got)-1])
		for i, v := range got[1 : len(got)-1] {
			require.Equal(t, tok.ImagePad, v, "position %d in the pad run", i)
		}
		assert.Equal(t, img.NumPatches()/4, 551, "merged token count")
	})
	t.Run("smallest grid", func(t *testing.T) {
		got, err := VisionBlockTokens(patched(2, 2), tok)
		require.NoError(t, err)
		assert.Equal(t, []int32{tok.VisionStart, tok.ImagePad, tok.VisionEnd}, got)
	})
	t.Run("rejects empty grid", func(t *testing.T) {
		_, err := VisionBlockTokens(&mediaimage.PatchedImage{GridT: 1, MergeSize: 2}, tok)
		require.Error(t, err)
		assert.ErrorContains(t, err, "no tokens")
	})
	t.Run("rejects nil image", func(t *testing.T) {
		_, err := VisionBlockTokens(nil, tok)
		require.Error(t, err)
		assert.ErrorContains(t, err, "nil image")
	})
}

func TestGridOf(t *testing.T) {
	t.Run("copies the pre-merge grid", func(t *testing.T) {
		g := GridOf(&mediaimage.PatchedImage{GridT: 2, GridH: 6, GridW: 8, MergeSize: 2})
		assert.Equal(t, MRoPEImageGrid{GridT: 2, GridH: 6, GridW: 8}, g)
	})
	t.Run("nil image gives the zero grid", func(t *testing.T) {
		assert.Equal(t, MRoPEImageGrid{}, GridOf(nil))
	})
}

func TestBuildQwen25VLPrompt(t *testing.T) {
	tok := DefaultQwen25VLSpecialTokens()

	t.Run("agrees with M-RoPE", func(t *testing.T) {
		img := patched(38, 58)
		tokens, grids, err := BuildQwen25VLPrompt("", "Convert this page to markdown.", img, tok, fakeEncode)
		require.NoError(t, err)
		require.Len(t, grids, 1)

		pos, err := ComputeMRoPEPositions(tokens, grids, DefaultQwen25VLMRoPEConfig())
		require.NoError(t, err, "prompt and grids must be mutually consistent")
		assert.Equal(t, int32(29-551), pos.PositionDelta)

		padSeen, distinctHW := 0, false
		for i, tk := range tokens {
			if tk != tok.ImagePad {
				assert.Equal(t, pos.H[i], pos.W[i], "text token %d must have h == w", i)
				continue
			}
			padSeen++
			if pos.H[i] != pos.W[i] {
				distinctHW = true
			}
		}
		assert.Equal(t, 551, padSeen)
		assert.True(t, distinctHW, "image tokens must carry distinct height/width coordinates")
	})

	t.Run("chat template structure", func(t *testing.T) {
		img := patched(4, 8)
		tokens, _, err := BuildQwen25VLPrompt("You are olmOCR.", "Read it.", img, tok, fakeEncode)
		require.NoError(t, err)

		starts, ends := 0, 0
		for _, tk := range tokens {
			switch tk {
			case tok.ImStart:
				starts++
			case tok.ImEnd:
				ends++
			}
		}
		assert.Equal(t, 3, starts)
		assert.Equal(t, 2, ends)
		assert.Equal(t, tok.ImStart, tokens[0], "prompt opens with <|im_start|>")

		idxOf := func(want int32) int {
			for i, tk := range tokens {
				if tk == want {
					return i
				}
			}
			return -1
		}
		visionStart := idxOf(tok.VisionStart)
		visionEnd := idxOf(tok.VisionEnd)
		require.Positive(t, visionStart)
		require.Greater(t, visionEnd, visionStart)

		userText, err := fakeEncode("Read it.")
		require.NoError(t, err)
		found := -1
		for i := visionEnd; i+len(userText) <= len(tokens); i++ {
			match := true
			for j, want := range userText {
				if tokens[i+j] != want {
					match = false
					break
				}
			}
			if match {
				found = i
				break
			}
		}
		assert.Greater(t, found, visionEnd, "user text must follow the vision block")
	})

	t.Run("default system prompt is used when empty", func(t *testing.T) {
		tokens, _, err := BuildQwen25VLPrompt("", "x", nil, tok, fakeEncode)
		require.NoError(t, err)
		want, _ := fakeEncode("system\nYou are a helpful assistant.")
		assert.Equal(t, want, tokens[1:1+len(want)])
		assert.Equal(t, tok.ImEnd, tokens[1+len(want)])
	})

	t.Run("custom system prompt", func(t *testing.T) {
		tokens, _, err := BuildQwen25VLPrompt("Be terse.", "x", nil, tok, fakeEncode)
		require.NoError(t, err)
		want, _ := fakeEncode("system\nBe terse.")
		assert.Equal(t, want, tokens[1:1+len(want)])
	})

	t.Run("ends by opening the assistant turn", func(t *testing.T) {
		tokens, _, err := BuildQwen25VLPrompt("", "x", nil, tok, fakeEncode)
		require.NoError(t, err)
		tail, _ := fakeEncode("assistant\n")
		assert.Equal(t, tail, tokens[len(tokens)-len(tail):])
		assert.Equal(t, tok.ImStart, tokens[len(tokens)-len(tail)-1])
	})

	t.Run("no image", func(t *testing.T) {
		tokens, grids, err := BuildQwen25VLPrompt("", "Hello.", nil, tok, fakeEncode)
		require.NoError(t, err)
		assert.Empty(t, grids)
		for _, tk := range tokens {
			assert.NotEqual(t, tok.ImagePad, tk)
			assert.NotEqual(t, tok.VisionStart, tk)
		}
		pos, err := ComputeMRoPEPositions(tokens, grids, DefaultQwen25VLMRoPEConfig())
		require.NoError(t, err)
		assert.Zero(t, pos.PositionDelta)
	})

	t.Run("requires an encode function", func(t *testing.T) {
		_, _, err := BuildQwen25VLPrompt("", "x", nil, tok, nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "encode function is required")
	})

	t.Run("propagates tokenizer errors", func(t *testing.T) {
		_, _, err := BuildQwen25VLPrompt("", "x", nil, tok, func(string) ([]int32, error) {
			return nil, fmt.Errorf("tokenizer unavailable")
		})
		require.Error(t, err)
		assert.ErrorContains(t, err, "tokenizer unavailable")
	})

	t.Run("propagates errors from a later tokenizer call", func(t *testing.T) {
		calls := 0
		_, _, err := BuildQwen25VLPrompt("", "x", nil, tok, func(s string) ([]int32, error) {
			calls++
			if calls == 3 {
				return nil, fmt.Errorf("third call fails")
			}
			return fakeEncode(s)
		})
		require.Error(t, err)
		assert.ErrorContains(t, err, "third call fails")
	})

	t.Run("rejects an image with no tokens", func(t *testing.T) {
		_, _, err := BuildQwen25VLPrompt("", "x", &mediaimage.PatchedImage{GridT: 1, MergeSize: 2}, tok, fakeEncode)
		assert.Error(t, err)
	})
}
