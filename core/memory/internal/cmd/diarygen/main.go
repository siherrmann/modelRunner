// diarygen writes the synthetic diary corpus + questions and scores answers.
//
//	diarygen gen   -out DIR [-seed 1] [-years 3]   -> DIR/entries.jsonl, DIR/questions.json
//	diarygen score -answers answers.jsonl          -> per-kind accuracy ({"id":..,"text":..} per line)
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/siherrmann/modelrunner/core/memory/eval"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Println("usage: diarygen gen|score ...")
		os.Exit(2)
	}
	fs := flag.NewFlagSet(os.Args[1], flag.ExitOnError)
	out := fs.String("out", "diary_out", "output dir")
	seed := fs.Int64("seed", 1, "seed")
	years := fs.Int("years", 3, "years")
	ans := fs.String("answers", "", "answers jsonl")
	_ = fs.Parse(os.Args[2:]) // ExitOnError
	c := eval.GenerateDiary(*seed, *years)
	switch os.Args[1] {
	case "gen":
		if err := os.MkdirAll(*out, 0o750); err != nil { // #nosec G703 -- the user names the output directory
			panic(err)
		}
		f, err := os.Create(filepath.Join(*out, "entries.jsonl")) // #nosec G703 -- the user names the output directory
		if err != nil {
			panic(err)
		}
		w := bufio.NewWriter(f)
		for _, e := range c.Entries {
			b, _ := json.Marshal(map[string]any{"date": e.Date.Format("2006-01-02"), "text": e.Text})
			_, _ = w.Write(append(b, '\n')) // Flush returns the first error
		}
		if err := errors.Join(w.Flush(), f.Close()); err != nil {
			panic(err)
		}
		qb, err := json.MarshalIndent(c.Questions, "", " ")
		if err != nil {
			panic(err)
		}
		if err := os.WriteFile(filepath.Join(*out, "questions.json"), qb, 0o600); err != nil { // #nosec G703 -- the user names the output directory
			panic(err)
		}
		fmt.Printf("%d entries, %d questions -> %s\n", len(c.Entries), len(c.Questions), *out)
	case "score":
		f, err := os.Open(*ans) // #nosec G703 -- the user names the answer file
		if err != nil {
			panic(err)
		}
		m := map[string]string{}
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<20)
		for sc.Scan() {
			var a struct{ ID, Text string }
			if json.Unmarshal(sc.Bytes(), &a) == nil {
				m[a.ID] = a.Text
			}
		}
		rp := eval.ScoreDiary(c, m)
		var ks []string
		for k := range rp.ByKind {
			ks = append(ks, k)
		}
		sort.Strings(ks)
		for _, k := range ks {
			v := rp.ByKind[k]
			fmt.Printf("%-10s %.2f (%d)\n", k, v[0]/v[1], int(v[1]))
		}
		fmt.Printf("mean %.3f\n", rp.Mean)
	}
}
