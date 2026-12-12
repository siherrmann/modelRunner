package brain

import (
	"context"
	"fmt"
	"github.com/siherrmann/modelrunner/core/modalities/llm"
	"strings"
	"time"

	"github.com/siherrmann/modelrunner/core/memory/caller"
	"github.com/siherrmann/modelrunner/core/memory/worker"
	"github.com/siherrmann/modelrunner/core/templates"
)

// memory_endless_text_turn.go: a turn, the global ingest of the text reader (see memory_endless_text.go).

// stripThinking drops a reasoning block from an answer that is stored as history.
func stripThinking(a string) string {
	if i := strings.LastIndex(a, "</think>"); i >= 0 {
		a = a[i+len("</think>"):]
	} else if strings.HasPrefix(strings.TrimSpace(a), "<think>") {
		return "" // cut inside the reasoning
	}
	return strings.TrimSpace(a)
}

// hotMessages are the turns of the hot window behind the system line (system "": Instruction).
func (e *Endless) hotMessages(system string) []templates.ChatMessage {
	var m []templates.ChatMessage
	if system == "" {
		system = e.Instruction
	}
	if system != "" {
		m = append(m, templates.ChatMessage{Role: "system", Content: system})
	}
	for _, t := range e.stm.Turns[e.stm.HotStart:] {
		m = append(m, templates.ChatMessage{Role: "user", Content: t.U}, templates.ChatMessage{Role: "assistant", Content: t.A})
	}
	return m
}

func (e *Endless) chatText(ctx context.Context, user, message string, o ChatOptions) (ChatResult, error) {
	e.turnMu.Lock()
	defer e.turnMu.Unlock()
	defer func() { e.lastActive.Store(time.Now().UnixNano()) }()
	var res ChatResult
	if o.Groups != nil {
		if err := e.activateTextAs(user, o.Groups, true); err != nil {
			return res, err
		}
	} else if err := e.Activate(user); err != nil {
		return res, err
	}
	if o.MaxTokens <= 0 {
		o.MaxTokens = 256
	}
	if !o.Ephemeral {
		e.exch.ResolveImplicit(e.user, message, e.member()) // the next message is the implicit verdict on the previous exchange
	}
	e.lastNotes = e.lastNotes[:0]
	t0 := time.Now()
	tb := e.stm
	qtoks, err := e.plainEnc(message)
	if err != nil {
		return res, err
	}
	// retrieval: lexical + emergent structure candidates of both scopes (no device probe), best excerpts as text (memory/caller)
	recall := ""
	var ev caller.Evidence
	var rc *caller.Recall
	rd, view := e.reader(), e.view()
	if e.Cfg.Admit && !o.NoAdmit && rd.Cfg.RecallOn() && view.HasStored() {
		tp := time.Now()
		rc = rd.Retrieve(view, qtoks)
		e.last = rc
		if rd.Relevant(rc) {
			ev, e.lastNotes = rd.EvidenceOf(view, rc, e.RecallText, tb.HotOffset())
			recall = ev.Join()
		}
		res.Probed, res.Probe = true, time.Since(tp)
		e.Stats.ProbePasses++
		e.Stats.ProbeNanos += int64(res.Probe)
	}
	slots, _, serr := e.MR.ContextSlotsForBatch(1)
	if serr != nil {
		return res, serr
	}
	final := func(rc string) string { return caller.Present(rc, message) }
	finalToks := func(rc string) int { t, _ := e.MR.Tokenizer.Encode(final(rc), false, true); return len(t) }
	// hot budget: evict the oldest turns in one go (down to 60%) so the prompt prefix stays stable between evictions
	budget := int(slots) - o.MaxTokens - finalToks(recall) - 64
	if e.Cfg.HotTokens > 0 && e.Cfg.HotTokens < budget {
		budget = e.Cfg.HotTokens
	}
	hot := 0
	for _, t := range tb.Turns[tb.HotStart:] {
		hot += t.N
	}
	if hot > budget {
		for tb.HotStart < len(tb.Turns) && hot > budget*6/10 {
			hot -= tb.Turns[tb.HotStart].N
			tb.HotStart++
		}
	}
	var toks []int32
	for {
		msgs := append(e.hotMessages(o.System), templates.ChatMessage{Role: "user", Content: final(recall)})
		prompt := templates.FormatChat(e.tmpl, msgs) + thinkSuffix(e.MR, e.NoThink)
		toks, err = e.MR.Tokenizer.Encode(prompt, true, true)
		if err != nil {
			return res, err
		}
		if len(toks)+o.MaxTokens+4 <= int(slots) {
			break
		}
		switch {
		case tb.HotStart < len(tb.Turns):
			tb.HotStart++
		case recall != "":
			recall, ev = "", caller.Evidence{}
		default:
			return res, fmt.Errorf("endless memory: the message needs %d tokens, the context holds %d (use --slots)", len(toks)+o.MaxTokens, slots)
		}
	}
	if err := e.applyPrincipalAdapters(); err != nil {
		return res, err
	}
	first := time.Duration(0)
	onTok := func(seq int, p string) {
		if seq != 0 {
			return
		}
		if first == 0 {
			first = time.Since(t0)
		}
		if o.OnToken != nil {
			o.OnToken(p)
		}
	}
	c := greedyCfg
	if o.Sampling != nil {
		c = *o.Sampling
	}
	x := &llm.BatchedExtras{ImageTokenID: -1, Speculative: e.Speculative, DraftTokens: e.DraftTokens}
	if o.Speculative != nil {
		x.Speculative, x.DraftTokens = o.Speculative, o.DraftTokens
	}
	x.MemHead = e.MemHead()                                         // W13: the memory head corrects every decode / verification row (nil: off)
	if len(e.MR.Extractor.GetModelConfig().LayerIsLinearAttn) > 0 { // hybrid: keep a state checkpoint where the next turn departs from this prompt
		if hb := e.histBoundary(toks, o.System, final(recall)); hb > 0 {
			x.CheckpointAt, x.ExactCheckpoints = [][]int{{hb}}, true
		}
	}
	prompts := [][]int32{toks}
	out, err := e.MR.GenerateBatched(ctx, prompts, c, o.MaxTokens, onTok, &e.LastStats, x)
	if err != nil {
		return res, err
	}
	ans := out[0]
	if recall != "" && !o.Ephemeral {
		// what the turn leaves for learning: which blocks it showed and which of them the answer used (append-only outcome log; no effect on the answer,
		// the worker applies it later: ApplyLearning)
		view.NoteTurn(worker.Hash16(message), rc.Results, e.RecallText, stripThinking(ans), e.member())
	}
	if !o.Ephemeral {
		if err := e.session().AppendTurn(message, stripThinking(ans)); err != nil {
			return res, err
		}
		e.exch.Remember(e.user, message, stripThinking(ans), e.stackName(), e.lastNotes, o.ShareTo)
		e.exch.RecordGroundedness(e.user, stripThinking(ans), e.stackName(), e.lastNotes)
		for _, tgt := range o.ShareTo {
			if err := e.Share(tgt, message, stripThinking(ans)); err != nil {
				return res, err
			}
		}
	}
	res.Answer, res.TTFT, res.Total = ans, first, time.Since(t0)
	res.Prompt, res.Prefilled, res.Cached, res.NewTokens = len(toks), e.LastStats.PrefillTokens, e.LastStats.CachedTokens, e.LastStats.PrefillTokens
	res.Stats = e.LastStats
	e.Stats.Turns++
	e.Stats.TTFTNanosLast = int64(first)
	return res, nil
}

// histBoundary is the prompt position where the final user message starts (the end of the hot history): the point the next turn's prompt
// shares with this one. Found as the divergence of this prompt from the same prompt with another final message.
func (e *Endless) histBoundary(toks []int32, system, finalMsg string) int {
	msgs := append(e.hotMessages(system), templates.ChatMessage{Role: "user", Content: "⁣"})
	other, err := e.MR.Tokenizer.Encode(templates.FormatChat(e.tmpl, msgs)+thinkSuffix(e.MR, e.NoThink), true, true)
	if err != nil {
		return 0
	}
	return commonPrefixLen(toks, other)
}

// commonPrefixLen is the length of the common leading run of a and b (same function as the prefix cache in llm; 6 lines, kept local so llm exports nothing for it).
func commonPrefixLen(a, b []int32) int {
	n := min(len(a), len(b))
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}
