package text

import (
	"regexp"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
)

// The expectations are the matches of the reference regexes (Python regex module).
func TestSplitWords(t *testing.T) {
	for name, c := range map[string]struct {
		re   *regexp.Regexp
		text string
		want []string
	}{
		"empty": {splitLlama3, "", nil},
		"indentation leaves a space for the word": {splitLlama3, "if x {\n        return y", []string{"if", " x", " {\n", "       ", " return", " y"}},
		"one space":                          {splitLlama3, "a b", []string{"a", " b"}},
		"spaces at the end":                  {splitLlama3, "a   ", []string{"a", "   "}},
		"spaces in front of a line break":    {splitLlama3, "a  \n\n b", []string{"a", "  \n\n", " b"}},
		"tabs":                               {splitLlama3, "\t\t}", []string{"\t", "\t", "}"}},
		"numbers in threes":                  {splitLlama3, "12345", []string{"123", "45"}},
		"contractions on their own":          {splitLlama3, "don't", []string{"don", "'t"}},
		"qwen3.5: digits one by one":         {splitQwen35, "The  capital is 123!", []string{"The", " ", " capital", " is", " ", "1", "2", "3", "!"}},
		"o200k: contractions with the word":  {splitO200k, "don't I'll I'M here", []string{"don't", " I'll", " I'M", " here"}},
		"o200k: capitals start a word":       {splitO200k, "camelCaseHTTPServer HelloWorld", []string{"camel", "Case", "HTTPServer", " Hello", "World"}},
		"o200k: slashes belong to the signs": {splitO200k, "a ://b", []string{"a", " ://", "b"}},
		"o200k: a sign belongs to its word":  {splitO200k, "path/to", []string{"path", "/to"}},
		"o200k: signs take the line break":   {splitO200k, "a, b!?\n", []string{"a", ",", " b", "!?\n"}},
		"o200k: numbers in threes":           {splitO200k, "12345", []string{"123", "45"}},
		"o200k: letters without case":        {splitO200k, "你好 über", []string{"你好", " über"}},
		"o200k: spaces and tab":              {splitO200k, "  \tx", []string{"  ", "\tx"}},
		"o200k: marks and line breaks": {splitO200k, "Ünïcödé ταυτότητα 日本語テキスト  \n  end",
			[]string{"Ünïcödé", " ταυτότητα", " 日本語テキスト", "  \n", " ", " end"}},
		"o200k: windows line breaks":             {splitO200k, "don't  STOP's\r\n\r\n x", []string{"don't", " ", " STOP's", "\r\n\r\n", " x"}},
		"o200k: spaces between and at the end":   {splitO200k, "a  b x   ", []string{"a", " ", " b", " x", "   "}},
		"tekken: numbers in threes from the end": {splitTekken, "n1234567 12", []string{"n", "1", "234", "567", " ", "12"}},
		"tekken: up to three digits":             {splitTekken, "123", []string{"123"}},
		"tekken: contractions are signs":         {splitTekken, "don't", []string{"don", "'t"}},
	} {
		t.Run(name, func(t *testing.T) { assert.Equal(t, c.want, splitWords(c.re, c.text)) })
	}
}

// FuzzSplitWords checks that no split loses or invents text.
func FuzzSplitWords(f *testing.F) {
	for _, s := range []string{"", "a  b\n\n c", "n1234567", "\u00a0\v x"} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) {
		s = strings.ToValidUTF8(s, "")
		for _, re := range []*regexp.Regexp{splitLlama3, splitQwen35, splitO200k, splitTekken} {
			assert.Equal(t, s, strings.Join(splitWords(re, s), ""))
		}
	})
}

func BenchmarkSplitWords(b *testing.B) {
	text := strings.Repeat("The quick brown fox jumps over 12345 lazy dogs.\n        ", 1000)
	b.SetBytes(int64(len(text)))
	for b.Loop() {
		splitWords(splitLlama3, text)
	}
}
