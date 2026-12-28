package worker

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/learn/gate"
)

func Test_sentences(t *testing.T) {
	t.Run("end marks and line ends separate, an open end counts", func(t *testing.T) {
		assert.Equal(t, []string{"One.", "Two!", "three", "four"}, sentences("One. Two!\nthree\n\n  four "))
	})
	t.Run("nothing", func(t *testing.T) { assert.Empty(t, sentences(" \n ")) })
}

func TestClaims(t *testing.T) {
	names := func(answer string) (out []string) {
		for _, c := range Claims(answer) {
			if c.Kind == gate.ClaimName {
				out = append(out, c.Text)
			}
		}
		return
	}
	t.Run("a common word at the start of a sentence is no name", func(t *testing.T) {
		assert.Equal(t, []string{"Zorblax"}, names("The crane lifts. It stops. Zorblax waits."))
		assert.Equal(t, []string{"Zorblax"}, names("The Zorblax runs. The Zorblax stops. Zorblax waits."), "one name is one claim")
	})
	t.Run("the article in front of a name is cut", func(t *testing.T) {
		assert.Equal(t, []string{"Falcon Project"}, names("The Falcon Project runs."))
	})
	t.Run("only common words at the start are no name", func(t *testing.T) { assert.Empty(t, names("However The crane lifts.")) })
	t.Run("the start after a colon is a start as well", func(t *testing.T) { assert.Empty(t, names("answer: The crane lifts.")) })
	t.Run("a name is claimed once", func(t *testing.T) {
		assert.Equal(t, []string{"Ingrid"}, names("we asked Ingrid and then Ingrid again"))
	})
	t.Run("a common word or two letters inside a sentence are no name", func(t *testing.T) {
		assert.Empty(t, names("say Yes to Al"))
	})
	t.Run("a number inside a quote is not counted twice", func(t *testing.T) {
		cs := Claims(`see "budget code 77" and 12,5.`)
		require.Len(t, cs, 2)
		assert.Equal(t, gate.Claim{Kind: gate.ClaimQuote, Text: "budget code 77"}, cs[0])
		assert.Equal(t, gate.Claim{Kind: gate.ClaimNumber, Text: "12,5"}, cs[1])
	})
}

func TestCheckAnswer(t *testing.T) {
	ex := []string{"The code is 1234."}
	t.Run("a number must occur as a whole", func(t *testing.T) {
		assert.Zero(t, CheckAnswer("it is 123", ex, nil).Supported)
		assert.Equal(t, 1, CheckAnswer("it is 1234", ex, nil).Supported)
	})
	t.Run("the verifier is asked only for what the text match misses", func(t *testing.T) {
		var asked []string
		g := CheckAnswer("it is 1234 or 99", ex, func(claim string, excerpts []string) bool {
			asked = append(asked, claim)
			assert.Equal(t, ex, excerpts)
			return true
		})
		assert.Equal(t, []string{"99"}, asked)
		assert.Equal(t, 2, g.Supported)
	})
}
