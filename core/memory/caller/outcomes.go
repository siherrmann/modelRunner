package caller

import (
	"errors"

	"github.com/siherrmann/modelrunner/core/memory/models"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// outcomes.go (W6, P5b): what a turn leaves behind for learning. The caller WRITES the outcome log of the principals (store.OutcomeLog) and nothing
// else: it never changes the structure and never influences an answer. The worker reads the log later from its watermark, applies the co-retrieval of
// the answers to the affinity (store.Maintenance.ApplyCoRetrieval) and builds training examples from the verified tool results.
//
//	NoteTurn   after an answer: which blocks were shown (per owning principal) and which of them the answer used
//	NoteTool   a verified tool result: the task, the normalised call, the class (ok / empty / error / missing path / test red), the blocks it was based on
//	NoteJudge  the user's /good or /bad about an earlier record

// NoteTurn records, for every principal whose blocks were among the first n results of a retrieval, one recall record in that principal's log: the blocks
// shown and the subset the answer used (the model-free test of the structure: the answer repeats a rare word of the block, store.Snapshot.Grounded).
// Stream blocks that were in the hot context already are not "shown". qHash is the hash of the question: the log holds no question text. member is the
// writer id of the request. Errors never reach the turn.
func (v View) NoteTurn(qHash string, rs []models.Result, n int, answer string, member uint32) {
	hot := 0
	if v.Stream != nil {
		hot = v.Stream.HotOffset()
	}
	var shown []models.Result
	for _, r := range rs {
		if len(shown) >= n {
			break
		}
		if r.Kind == models.User && v.Stream != nil {
			if ord, ok := v.Stream.Ord(r.Ref); ok && (ord+1)*models.StreamBlockTokens > hot {
				continue // was in the hot context already
			}
		}
		shown = append(shown, r)
	}
	if len(shown) < 2 {
		return
	}
	mems := []*store.Memory{v.Mem.Global()}
	if v.UserMem != nil {
		mems = append(mems, v.UserMem)
	}
	mems = append(mems, v.GroupSides()...)
	for _, pm := range mems {
		var refs []uint64
		for _, r := range shown {
			if pm.Owns(r) {
				refs = append(refs, uint64(r.Ref))
			}
		}
		if len(refs) < 2 {
			continue
		}
		rec := models.Outcome{Kind: models.OutcomeRecall, Q: qHash, Refs: refs, Member: member}
		if answer != "" && pm.HasIndex() {
			sn := pm.ReadView()
			for _, ref := range refs {
				if sn.Grounded(ref, answer) {
					rec.Ground = append(rec.Ground, ref)
				}
			}
			sn.Close()
		}
		_, _ = pm.OutcomeLog().Append(rec)
	}
}

// NoteTool records a verified tool result in the log of the active user. refs are the stored blocks the call was based on (may be empty).
func (v View) NoteTool(task, call string, class models.OutcomeClass, refs []uint64, member uint32) (uint64, error) {
	if v.UserMem == nil {
		return 0, errors.New("caller: no active user to record a tool outcome for")
	}
	return v.UserMem.OutcomeLog().CreateOutcome(task, call, class, refs, member)
}

// NoteJudge records the user's verdict (+1 good, -1 bad) about the record of (Seq; 0 = the newest earlier record) in the log of the active user.
func (v View) NoteJudge(of uint64, verdict int8, member uint32) error {
	if v.UserMem == nil {
		return errors.New("caller: no active user to record a judgement for")
	}
	_, err := v.UserMem.OutcomeLog().JudgeOutcome(of, verdict, member)
	return err
}
