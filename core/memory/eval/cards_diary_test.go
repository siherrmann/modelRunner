package eval

import (
	"testing"

	"github.com/siherrmann/modelrunner/core/memory/caller"
	"github.com/siherrmann/modelrunner/core/memory/store"
)

// TestStreamCardsOnTheDiary shows the time-index cards of the generated diary for the questions of the overview suite's history part (model-free). The
// leniency of the check is high (any number of the card inside the tolerance counts); the live suite reads the cards the way the model does.
func TestStreamCardsOnTheDiary(t *testing.T) {
	d := GenerateDiary(1, 1)
	stm := &store.Stream{}
	for _, e := range d.Entries {
		stm.Turns = append(stm.Turns, store.Turn{U: e.Text, A: "Noted."})
	}
	qs := HistoryQuestions(d, 4, true)
	var sum float64
	for _, q := range qs {
		card := caller.StreamCards(stm, q.Text)
		s := DiaryScore(q, card)
		sum += s
		if card == "" {
			t.Errorf("%s: no card for %q", q.ID, q.Text)
		}
	}
	t.Logf("lenient upper bound over %d questions: %.2f", len(qs), sum/float64(len(qs)))
}
