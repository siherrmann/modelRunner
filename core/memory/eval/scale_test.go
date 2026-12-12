package eval

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/modelrunner/core/memory/models"
)

// selfChild is the child command of the scale suite in the tests: this test binary, running only TestScaleChild, which acts as the child when its
// arguments after "--" carry --scale-child. extra goes in front of the child arguments: `--child-output TEXT` makes the child print TEXT instead of
// measuring (the parse errors of scaleChildOpen).
func selfChild(extra ...string) []string {
	return append([]string{os.Args[0], "-test.run=^TestScaleChild$", "--"}, extra...)
}

// builtScaleDir ingests docs documents of b into a fresh directory and closes it.
func builtScaleDir(t *testing.T, b scaleBench, docs int) string {
	t.Helper()
	d := t.TempDir()
	m, ms, err := b.open(d, b.cfg())
	require.NoError(t, err)
	for i := 0; i < docs; i++ {
		require.NoError(t, b.ingest(m, i))
	}
	b.settle(ms)
	require.NoError(t, m.Close())
	return d
}

func Test_scaleSuite_Name(t *testing.T) {
	t.Run("the suite name", func(t *testing.T) {
		assert.Equal(t, "scale", scaleSuite{}.Name())
	})
}

func Test_scaleSuite_Doc(t *testing.T) {
	t.Run("no model", func(t *testing.T) {
		assert.Contains(t, scaleSuite{}.Doc(), "no model")
	})
}

func Test_scaleSuite_NeedsModel(t *testing.T) {
	t.Run("model free", func(t *testing.T) {
		assert.False(t, scaleSuite{}.NeedsModel())
	})
}

func Test_scaleSuite_Thresholds(t *testing.T) {
	t.Run("the open and footprint bounds at 10M tokens, the crash bounds always", func(t *testing.T) {
		for _, th := range (scaleSuite{}).Thresholds() {
			if strings.Contains(th.Metric, "failures") {
				assert.Equal(t, 1, th.MinN, th.Metric)
			} else {
				assert.Equal(t, 10_000_000, th.MinN, th.Metric)
			}
		}
	})
}

func Test_scaleSuite_Setup(t *testing.T) {
	t.Run("the tokens are the items", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.ScaleTokens = 1000
		fx, err := scaleSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		assert.Equal(t, 1000, fx.Items)
		env.Opts.Seed = 2
		fx2, err := scaleSuite{}.Setup(context.Background(), env)
		require.NoError(t, err)
		assert.NotEqual(t, fx.Hash, fx2.Hash)
	})
	t.Run("no tokens", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.ScaleTokens = 0
		_, err := scaleSuite{}.Setup(context.Background(), env)
		var sk *skipError
		assert.ErrorAs(t, err, &sk)
	})
}

func Test_scaleDoc(t *testing.T) {
	t.Run("a marker and a deterministic Zipf stream", func(t *testing.T) {
		a := scaleDoc(3, 2)
		assert.Len(t, a, 2*blockTokens)
		assert.Equal(t, int32(1_000_003), a[0])
		assert.Equal(t, a, scaleDoc(3, 2))
		for _, x := range a[1:] {
			assert.Less(t, x, int32(zipfVocab))
		}
	})
}

func Test_scaleBench_weave(t *testing.T) {
	t.Run("the blocks of the document named by the ID", func(t *testing.T) {
		bs, err := scaleBench{docBlocks: 3}.weave(models.Document{ID: "doc5"})
		require.NoError(t, err)
		require.Len(t, bs, 3)
		assert.Equal(t, int32(1_000_005), bs[0].Tokens[0])
		assert.Len(t, bs[2].Tokens, blockTokens)
	})
}

func Test_scaleText(t *testing.T) {
	t.Run("one word per token", func(t *testing.T) {
		assert.Equal(t, "w1 w20 w300", scaleText([]int32{1, 20, 300}))
		assert.Equal(t, "", scaleText(nil))
	})
}

func Test_scaleBench_cfg(t *testing.T) {
	t.Run("the store configuration of the benchmark", func(t *testing.T) {
		c := scaleBench{softUnits: 7}.cfg()
		assert.Equal(t, "openbench", c.Tokenizer)
		assert.Equal(t, 64, c.Dim)
		assert.Equal(t, int64(7), c.SoftUnits)
	})
}

func Test_scaleBench_open(t *testing.T) {
	t.Run("with the structure index", func(t *testing.T) {
		b := scaleBench{docBlocks: 2, withStr: true}
		m, ms, err := b.open(t.TempDir(), b.cfg())
		require.NoError(t, err)
		assert.NotNil(t, ms)
		require.NoError(t, m.Close())
	})
	t.Run("a directory that cannot be made", func(t *testing.T) {
		b := scaleBench{docBlocks: 2}
		_, _, err := b.open(filepath.Join(fileAt(t), "d"), b.cfg())
		assert.Error(t, err)
	})
}

func Test_scaleBench_ingest(t *testing.T) {
	t.Run("one document per call", func(t *testing.T) {
		b := scaleBench{docBlocks: 2}
		m, _, err := b.open(t.TempDir(), b.cfg())
		require.NoError(t, err)
		defer m.Close()
		require.NoError(t, b.ingest(m, 0))
		require.NoError(t, b.ingest(m, 1))
		assert.Equal(t, int64(4), m.Global().Blocks())
	})
}

func Test_scaleBench_settle(t *testing.T) {
	t.Run("with and without the structure index", func(t *testing.T) {
		for _, withStr := range []bool{true, false} {
			b := scaleBench{docBlocks: 2, withStr: withStr}
			m, ms, err := b.open(t.TempDir(), b.cfg())
			require.NoError(t, err)
			require.NoError(t, b.ingest(m, 0))
			b.settle(ms)
			require.NoError(t, m.Close())
		}
	})
}

func Test_rnd(t *testing.T) {
	t.Run("three decimals", func(t *testing.T) {
		assert.Equal(t, 1.235, rnd(1.2346))
		assert.Equal(t, 0.0, rnd(0.0004))
	})
}

func Test_scaleSuite_Run(t *testing.T) {
	t.Run("the cold open and the kill test in a child process", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Data = t.TempDir()
		env.Opts.ScaleTokens, env.Opts.DocBlocks, env.Opts.ScaleStruct = 4000, 4, false
		env.Opts.CrashEvery, env.Opts.KillRounds = 0, 1
		env.Self = selfChild()
		env.ProcStats = func() (float64, float64, uint32) { return 64, 32, 1 }
		r := RunSuite(context.Background(), env, scaleSuite{})
		require.NotEqual(t, Error, r.Verdict, r.Error)
		m, ok := metricOf(r, "scale.kill_failures")
		require.True(t, ok)
		assert.Equal(t, 0.0, m.Value)
		assert.Equal(t, 1, m.N)
		_, ok = metricOf(r, "scale.crash_failures")
		assert.False(t, ok, "no crash matrix")
		m, ok = metricOf(r, "scale.rss_after_ingest_mb")
		require.True(t, ok)
		assert.Equal(t, 64.0, m.Value)
		assert.NotContains(t, strings.Join(r.Notes, " "), "measured in this process")
	})
	t.Run("no scratch directory", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Data = fileAt(t)
		env.Opts.ScaleTokens = 1000
		_, err := scaleSuite{}.Run(context.Background(), env, Fixture{})
		assert.Error(t, err)
	})
	t.Run("the child cannot be started", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Data = t.TempDir()
		env.Opts.ScaleTokens, env.Opts.DocBlocks, env.Opts.ScaleStruct = 1000, 2, false
		env.Self = []string{filepath.Join(t.TempDir(), "none")}
		_, err := scaleSuite{}.Run(context.Background(), env, Fixture{})
		assert.ErrorContains(t, err, "open child")
	})
}

func Test_metricValue(t *testing.T) {
	r := &Result{Metrics: []Metric{{Name: "a", Value: 2}}}
	t.Run("a recorded metric", func(t *testing.T) {
		assert.Equal(t, 2.0, metricValue(r, "a"))
	})
	t.Run("a missing metric is zero", func(t *testing.T) {
		assert.Equal(t, 0.0, metricValue(r, "b"))
	})
}

func Test_scaleRecordOpen(t *testing.T) {
	type rec struct {
		name, unit string
		v          float64
	}
	collect := func(v vals, suffix string) []rec {
		var out []rec
		scaleRecordOpen(&Result{}, func(n string, x float64, u string) { out = append(out, rec{n, u, x}) }, v, suffix)
		return out
	}
	t.Run("sorted, with units", func(t *testing.T) {
		assert.Equal(t, []rec{{"blocks", "blocks", 3}, {"open_seconds", "s", 1}, {"runs", "", 2}}, collect(vals{"open_seconds": 1, "runs": 2, "blocks": 3}, ""))
	})
	t.Run("the suffix after a crash", func(t *testing.T) {
		assert.Equal(t, []rec{{"blocks_after_crash", "blocks", 3}, {"open_after_crash_seconds", "s", 1}}, collect(vals{"open_seconds": 1, "blocks": 3}, "_after_crash"))
	})
	t.Run("nothing measured", func(t *testing.T) {
		assert.Empty(t, collect(nil, ""))
	})
}

func Test_scaleBuild(t *testing.T) {
	t.Run("ingest, close and the disk footprint", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.ScaleTokens = 1000
		env.ProcStats = func() (float64, float64, uint32) { return 10, 5, 1 }
		b := scaleBench{docBlocks: 2}
		res := &Result{}
		got := map[string]float64{}
		n, err := scaleBuild(env, b, t.TempDir(), res, func(name string, v float64, _ string) { got[name] = v })
		require.NoError(t, err)
		assert.Equal(t, 4*2*blockTokens, n, "whole documents")
		assert.Equal(t, float64(n), got["tokens"])
		assert.Equal(t, 10.0, got["rss_after_ingest_mb"])
		assert.Greater(t, got["disk_bytes"], 0.0)
	})
	t.Run("the directory cannot be opened", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.ScaleTokens = 1000
		_, err := scaleBuild(env, scaleBench{docBlocks: 2}, filepath.Join(fileAt(t), "d"), &Result{}, func(string, float64, string) {})
		assert.Error(t, err)
	})
}

func Test_scaleDisk(t *testing.T) {
	t.Run("bytes per token by file kind", func(t *testing.T) {
		d := t.TempDir()
		for name, size := range map[string]int{"blocks.1": 10, "units.2": 20, "post.run": 30, "meta.run": 40, "prov.run": 50, "feed.run": 60, "edges.run": 70, "a.seg": 80,
			"manifest-1": 90, "other.bin": 100} {
			putFile(t, d, "s/"+name, strings.Repeat("x", size))
		}
		got := map[string]float64{}
		scaleDisk(d, 10, func(name string, v float64, _ string) { got[name] = v })
		assert.Equal(t, 550.0, got["disk_bytes"])
		assert.Equal(t, 55.0, got["disk_bytes_per_token"])
		for k, v := range map[string]float64{"blocks": 1, "units": 2, "postings": 3, "meta": 4, "provenance": 5, "word-stream": 6, "graph+hier+ckpt": 7, "wal": 8, "manifest": 9, "other": 10} {
			assert.Equal(t, v, got["disk_"+k+"_bytes_per_token"], k)
		}
	})
}

func Test_scaleOpenOnce(t *testing.T) {
	t.Run("open, resident bytes and the first queries", func(t *testing.T) {
		b := scaleBench{docBlocks: 2, withStr: true}
		d := builtScaleDir(t, b, 3)
		v, err := scaleOpenOnce(b, d, func() float64 { return 1 })
		require.NoError(t, err)
		assert.Equal(t, 6.0, v["blocks"])
		assert.Equal(t, 1.0, v["open_rss_mb"])
		assert.Greater(t, v["open_heap_bytes_per_token"], 0.0)
		assert.Equal(t, 1.0, v["first_lex_query_hits"], "document 1 is found by its marker")
		assert.Contains(t, v, "warm_struct_query_median_ms")
	})
	t.Run("an empty directory without the structure index", func(t *testing.T) {
		b := scaleBench{docBlocks: 2}
		v, err := scaleOpenOnce(b, t.TempDir(), func() float64 { return 0 })
		require.NoError(t, err)
		assert.NotContains(t, v, "open_heap_bytes_per_token")
		assert.NotContains(t, v, "first_struct_query_ms")
	})
	t.Run("a directory that cannot be opened", func(t *testing.T) {
		_, err := scaleOpenOnce(scaleBench{docBlocks: 2}, filepath.Join(fileAt(t), "d"), func() float64 { return 0 })
		assert.Error(t, err)
	})
}

func Test_rssOf(t *testing.T) {
	t.Run("the working set of the process statistics", func(t *testing.T) {
		env := NewEnv(nil)
		env.ProcStats = func() (float64, float64, uint32) { return 12, 3, 4 }
		assert.Equal(t, 12.0, rssOf(env)())
	})
	t.Run("zero without statistics", func(t *testing.T) {
		assert.Equal(t, 0.0, rssOf(NewEnv(nil))())
		assert.Equal(t, 0.0, rssOf(nil)())
	})
}

func Test_scaleOpen(t *testing.T) {
	b := scaleBench{docBlocks: 2}
	d := builtScaleDir(t, b, 2)
	t.Run("in this process without a child command", func(t *testing.T) {
		v, warm, err := scaleOpen(NewEnv(nil), b, d)
		require.NoError(t, err)
		assert.True(t, warm)
		assert.Equal(t, 4.0, v["blocks"])
	})
	t.Run("in a child process", func(t *testing.T) {
		env := NewEnv(nil)
		env.Self = selfChild()
		v, warm, err := scaleOpen(env, b, d)
		require.NoError(t, err)
		assert.False(t, warm)
		assert.Equal(t, 4.0, v["blocks"])
	})
}

func Test_scaleBench_childArgs(t *testing.T) {
	t.Run("the flags of the child", func(t *testing.T) {
		assert.Equal(t, []string{"--scale-child", "open", "--dir", "/d", "--scale-struct=true", "--doc-blocks", "4"}, scaleBench{docBlocks: 4, withStr: true}.childArgs("open", "/d"))
	})
}

func Test_scaleChildOpen(t *testing.T) {
	b := scaleBench{docBlocks: 2}
	d := builtScaleDir(t, b, 1)
	env := NewEnv(nil)
	env.Self = selfChild()
	t.Run("the measurement of the child as JSON", func(t *testing.T) {
		v, err := scaleChildOpen(env, b, d)
		require.NoError(t, err)
		assert.Equal(t, 2.0, v["blocks"])
	})
	t.Run("the child fails", func(t *testing.T) {
		_, err := scaleChildOpen(env, b, filepath.Join(fileAt(t), "d"))
		assert.ErrorContains(t, err, "open child: ")
	})
	t.Run("the child prints broken JSON", func(t *testing.T) {
		_, err := scaleChildOpen(&Env{Self: selfChild("--child-output", "{broken")}, b, d)
		assert.ErrorContains(t, err, "open child output: ")
	})
	t.Run("the child prints no JSON", func(t *testing.T) {
		_, err := scaleChildOpen(&Env{Self: selfChild("--child-output", "no json")}, b, d)
		assert.ErrorContains(t, err, "open child output: ")
	})
}

func Test_scaleCrashOpen(t *testing.T) {
	t.Run("the WAL tail is replayed at the open", func(t *testing.T) {
		b := scaleBench{docBlocks: 2}
		d := builtScaleDir(t, b, 2)
		out, err := scaleCrashOpen(NewEnv(nil), b, d, 2*2*blockTokens)
		require.NoError(t, err)
		assert.Equal(t, float64(8*2*blockTokens), out["tail"]["tokens"])
		assert.Greater(t, out["tail"]["wal_bytes_per_token"], 0.0)
		assert.Equal(t, float64(2+8)*2, out["open"]["blocks"])
		assert.Greater(t, out["open"]["replayed_tail_batches"], 0.0)
	})
	t.Run("a directory that cannot be opened", func(t *testing.T) {
		_, err := scaleCrashOpen(NewEnv(nil), scaleBench{docBlocks: 2}, filepath.Join(fileAt(t), "d"), 0)
		assert.Error(t, err)
	})
}

func Test_scaleBench_smallWorkload(t *testing.T) {
	t.Run("eight acknowledged documents", func(t *testing.T) {
		b := scaleBench{docBlocks: 2, withStr: true}
		acked, m := b.smallWorkload(t.TempDir(), b.cfg())
		require.NotNil(t, m)
		assert.Equal(t, []int{0, 1, 2, 3, 4, 5, 6, 7}, acked)
	})
	t.Run("a directory that cannot be opened", func(t *testing.T) {
		b := scaleBench{docBlocks: 2}
		acked, m := b.smallWorkload(filepath.Join(fileAt(t), "d"), b.cfg())
		assert.Nil(t, acked)
		assert.Nil(t, m)
	})
}

func Test_scaleBench_verify(t *testing.T) {
	b := scaleBench{docBlocks: 2}
	d := builtScaleDir(t, b, 2)
	t.Run("every acknowledged document is there", func(t *testing.T) {
		assert.NoError(t, b.verify(d, []int{0, 1}))
	})
	t.Run("a lost document", func(t *testing.T) {
		assert.ErrorContains(t, b.verify(d, []int{0, 1, 2}), "acknowledged document 2 lost")
	})
	t.Run("too few blocks", func(t *testing.T) {
		big := scaleBench{docBlocks: 9}
		assert.ErrorContains(t, big.verify(d, []int{0, 1}), "18 acknowledged")
	})
	t.Run("the directory cannot be reopened", func(t *testing.T) {
		assert.ErrorContains(t, b.verify(filepath.Join(fileAt(t), "d"), nil), "reopen: ")
	})
}

func Test_scaleCrashMatrix(t *testing.T) {
	t.Run("no acknowledged document is lost at any crash point", func(t *testing.T) {
		pts, ops, bad, el := scaleCrashMatrix(scaleBench{docBlocks: 2}, 1000)
		assert.Greater(t, ops, 0)
		assert.Equal(t, 2, pts, "one clean and one torn crash point")
		assert.Equal(t, 0, bad)
		assert.Greater(t, el.Nanoseconds(), int64(0))
	})
}

// childFlag returns the value of the flag name in the arguments of the child.
func childFlag(args []string, name string) string {
	for i, a := range args {
		if a == name && i+1 < len(args) {
			return args[i+1]
		}
		if v, ok := strings.CutPrefix(a, name+"="); ok {
			return v
		}
	}
	return ""
}

func TestScaleChild(t *testing.T) {
	if args := flag.Args(); childFlag(args, "--scale-child") != "" { // the child process of the scale tests (selfChild)
		if s := childFlag(args, "--child-output"); s != "" {
			fmt.Print(s)
			os.Exit(0)
		}
		blocks, _ := strconv.Atoi(childFlag(args, "--doc-blocks"))
		start, _ := strconv.Atoi(childFlag(args, "--start"))
		err := ScaleChild(childFlag(args, "--scale-child"), childFlag(args, "--dir"), childFlag(args, "--scale-struct") == "true", blocks, start, os.Stdout, func() float64 { return 0 })
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	b := scaleBench{docBlocks: 2}
	d := builtScaleDir(t, b, 1)
	t.Run("open prints the measurement as JSON", func(t *testing.T) {
		var out bytes.Buffer
		require.NoError(t, ScaleChild("open", d, false, 2, 0, &out, func() float64 { return 5 }))
		var v vals
		require.NoError(t, json.Unmarshal(out.Bytes(), &v))
		assert.Equal(t, 5.0, v["open_rss_mb"])
		assert.Equal(t, 2.0, v["blocks"])
	})
	t.Run("open of a directory that cannot be opened", func(t *testing.T) {
		assert.Error(t, ScaleChild("open", filepath.Join(fileAt(t), "d"), false, 2, 0, &bytes.Buffer{}, func() float64 { return 0 }))
	})
	t.Run("kill of a directory that cannot be opened", func(t *testing.T) {
		assert.Error(t, ScaleChild("kill", filepath.Join(fileAt(t), "d"), false, 2, 0, &bytes.Buffer{}, func() float64 { return 0 }))
	})
	t.Run("an unknown mode", func(t *testing.T) {
		assert.ErrorContains(t, ScaleChild("bogus", d, false, 2, 0, &bytes.Buffer{}, nil), `unknown --scale-child mode "bogus"`)
	})
}

func Test_scaleKill(t *testing.T) {
	t.Run("without a child command", func(t *testing.T) {
		res := &Result{}
		bad, n, err := scaleKill(NewEnv(nil), scaleBench{}, 3, res)
		require.NoError(t, err)
		assert.Equal(t, [2]int{0, 0}, [2]int{bad, n})
		assert.Contains(t, res.Notes[0], "kill test not run")
	})
	t.Run("killed children lose no acknowledged document", func(t *testing.T) {
		var out strings.Builder
		env := NewEnv(&out)
		env.Opts.Data = t.TempDir()
		env.Self = selfChild()
		bad, n, err := scaleKill(env, scaleBench{withStr: true}, 2, env.NewResult("scale"))
		require.NoError(t, err)
		assert.Equal(t, 0, bad)
		assert.Equal(t, 2, n)
		assert.Contains(t, out.String(), "round 1: killed after ")
		assert.NotContains(t, out.String(), "FAIL")
	})
	t.Run("no scratch directory", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Data = fileAt(t)
		env.Self = selfChild()
		_, _, err := scaleKill(env, scaleBench{}, 1, &Result{})
		assert.Error(t, err)
	})
	t.Run("the child cannot be started", func(t *testing.T) {
		env := NewEnv(nil)
		env.Opts.Data = t.TempDir()
		env.Self = []string{filepath.Join(t.TempDir(), "none")}
		_, _, err := scaleKill(env, scaleBench{}, 1, &Result{})
		assert.Error(t, err)
	})
}
