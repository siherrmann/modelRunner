package layer

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestLayerBasics(t *testing.T) {
	l := New()
	l.AddSource("app/tier/cache.go", "package tier\nimport \"example.com/app/fp16\"\nfunc NewCache() {}\n")
	l.AddSource("app/tier/ivf.go", "package tier\nfunc NewIVF() { NewCache() }\n")
	l.AddSource("app/tier/ivf_test.go", "package tier\nfunc TestIVF() {}\n")
	l.AddSource("app/fp16/fp16.go", "package fp16\nfunc Half() {}\n")
	l.AddSource("docs/plan.md", "# The storage plan\nSee app/tier for details.\n")
	c, ok := l.DirCard("app/tier")
	if !ok || len(c.Files) != 3 || c.NSrcTotal != 3 || c.Ext[".go"] != 3 {
		t.Fatalf("card %+v", c)
	}
	if root, _ := l.DirCard(""); root.NSrcTotal != 5 {
		t.Fatalf("root total %d", root.NSrcTotal)
	}
	w := l.WhereDefined("NewCache", 2)
	if len(w) != 2 || w[0].Dir != "app/tier" {
		t.Fatalf("where %+v", w)
	}
	refs := l.OutRefs("app/tier")
	if len(refs) != 1 || refs[0].Dir != "app/fp16" {
		t.Fatalf("outrefs %+v (the prose mention in the markdown file must not count)", refs)
	}
	if r := l.TitleSearch("storage plan", 1); len(r) != 1 || r[0].Source != "docs/plan.md" {
		t.Fatalf("title %+v", r)
	}
	if tt := l.TopTerms("app/tier", 3); len(tt) != 3 {
		t.Fatalf("terms %v", tt)
	}
}

func TestLayer_OutRefs(t *testing.T) {
	l := New()
	l.AddSource("app/tier/cache.go", "package tier\nimport \"example.com/app/fp16\"\n")
	l.AddSource("app/fp16/fp16.go", "package fp16\n")
	t.Run("a directory names the ones it imports", func(t *testing.T) {
		refs := l.OutRefs("app/tier")
		if assert.Len(t, refs, 1) {
			assert.Equal(t, "app/fp16", refs[0].Dir)
		}
	})
	t.Run("an unknown directory names none", func(t *testing.T) {
		assert.Nil(t, l.OutRefs("app/none"))
	})
}
