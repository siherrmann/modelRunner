package autograd

import (
	"fmt"
	"sort"
	"strings"
	"time"
)

// Prof is a per-op-kind timer of the executor (forward, checkpoint recompute, backward). With Sync set every node is followed by a
// device synchronisation so the time includes the device work of that node (this serialises the host and the device: use it to attribute
// time, not to measure throughput).
type Prof struct {
	Sync func()
	Kind map[string]*ProfStat // "fwd|moe", "restore|moe", "bwd|moe"
	Node map[string]*ProfStat // same keys per node name (layer resolved)
}

// ProfStat is a count and a total time.
type ProfStat struct {
	N int
	D time.Duration
}

func (p *Prof) add(phase string, kind, node string, d time.Duration) {
	if p.Kind == nil {
		p.Kind, p.Node = map[string]*ProfStat{}, map[string]*ProfStat{}
	}
	for _, m := range []struct {
		mp  map[string]*ProfStat
		key string
	}{{p.Kind, phase + "|" + kind}, {p.Node, phase + "|" + node}} {
		s := m.mp[m.key]
		if s == nil {
			s = &ProfStat{}
			m.mp[m.key] = s
		}
		s.N++
		s.D += d
	}
}

func (p *Prof) begin() time.Time { return time.Now() }

func (p *Prof) end(phase string, t0 time.Time, kind, node string) {
	if p.Sync != nil {
		p.Sync()
	}
	p.add(phase, kind, node, time.Since(t0))
}

// Report is a table of the time per (phase, op kind), largest first.
func (p *Prof) Report() string {
	type row struct {
		k string
		s *ProfStat
	}
	var rows []row
	var total time.Duration
	for k, s := range p.Kind {
		rows = append(rows, row{k, s})
		total += s.D
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].s.D > rows[j].s.D })
	var b strings.Builder
	fmt.Fprintf(&b, "%-24s %8s %12s %7s\n", "phase|kind", "calls", "total ms", "share")
	for _, r := range rows {
		fmt.Fprintf(&b, "%-24s %8d %12.1f %6.1f%%\n", r.k, r.s.N, float64(r.s.D)/1e6, 100*float64(r.s.D)/float64(total))
	}
	fmt.Fprintf(&b, "%-24s %8s %12.1f\n", "TOTAL", "", float64(total)/1e6)
	return b.String()
}

// Reset clears the counters.
func (p *Prof) Reset() { p.Kind, p.Node = nil, nil }
