package text

import (
	"reflect"
	"testing"
)

// The expectations are the matches of the reference regex (Python regex module).
func Test_splitGPT4o(t *testing.T) {
	cases := []struct {
		in   string
		want []string
	}{
		{"Hello world", []string{"Hello", " world"}},
		{"I'M here", []string{"I'M", " here"}},
		{"HelloWorld foo", []string{"Hello", "World", " foo"}},
		{"a  b", []string{"a", " ", " b"}},
		{"x   ", []string{"x", "   "}},
		{"12345", []string{"123", "45"}},
		{"line\n\nnext", []string{"line", "\n\n", "next"}},
		{"a, b!?\n", []string{"a", ",", " b", "!?\n"}},
		{"path/to", []string{"path", "/to"}},
		{"  \tx", []string{"  ", "\tx"}},
		{"Ünïcödé ταυτότητα 日本語テキスト  \n  end", []string{"Ünïcödé", " ταυτότητα", " 日本語テキスト", "  \n", " ", " end"}},
		{"don't  STOP's\r\n\r\n x", []string{"don't", " ", " STOP's", "\r\n\r\n", " x"}},
	}
	for _, c := range cases {
		if got := splitGPT4o(c.in); !reflect.DeepEqual(got, c.want) {
			t.Errorf("splitGPT4o(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}
