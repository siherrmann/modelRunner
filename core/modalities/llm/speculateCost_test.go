package llm

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
)

func TestClassOf(t *testing.T) {
	assert.Equal(t, 2, classOf(1))
	assert.Equal(t, 8, classOf(5))
	assert.Equal(t, 15, classOf(15))
	assert.Equal(t, 31, classOf(99))
}

// ledgerWithPlain returns a ledger that has measured a 10 ms plain step of one row.
func ledgerWithPlain() *specLedger {
	l := newSpecLedger()
	for i := 0; i < 5; i++ {
		l.observe(1, 1, 1, 10*time.Millisecond, gainMid)
	}
	return l
}

func TestSpecLedger_stopsAWidthThatLoses(t *testing.T) {
	l := ledgerWithPlain()
	assert.Equal(t, 15, l.allow(15, gainMid), "nothing known: every width is offered")
	// A 16-position tile costing 4 plain steps that emits 2 tokens loses 2 steps per round.
	l.observe(1, 16, 2, 40*time.Millisecond, gainMid) // first run compiles: not measured
	for i := 0; i < ledgerMinRounds-1; i++ {
		l.observe(1, 16, 2, 40*time.Millisecond, gainMid)
	}
	assert.Equal(t, 15, l.allow(15, gainMid), "too few measured rounds")
	l.observe(1, 16, 2, 40*time.Millisecond, gainMid)
	assert.Equal(t, 8, l.allow(15, gainMid), "the 15-node width is stopped, the next narrower one is offered")
	assert.Equal(t, 8, l.allow(31, gainMid), "and every wider one")
	assert.Equal(t, 5, l.allow(5, gainMid))
	for i := 0; i < ledgerCooldown; i++ { // after the cool-down it is offered again
		l.observe(1, 1, 1, 10*time.Millisecond, gainMid)
	}
	assert.Equal(t, 15, l.allow(15, gainMid))
}

func TestSpecLedger_backoffDoubles(t *testing.T) {
	l := ledgerWithPlain()
	for i := 0; i <= ledgerMinRounds; i++ { // the first run compiles
		l.observe(1, 16, 1, 40*time.Millisecond, gainMid) // stopped for ledgerCooldown
	}
	for i := 0; i < ledgerCooldown; i++ {
		l.observe(1, 1, 1, 10*time.Millisecond, gainMid)
	}
	assert.Equal(t, 15, l.allow(15, gainMid))
	l.observe(1, 16, 1, 40*time.Millisecond, gainMid) // the probe loses: stopped at once, twice as long
	assert.Equal(t, 8, l.allow(15, gainMid))
	for i := 0; i < ledgerCooldown; i++ {
		l.observe(1, 1, 1, 10*time.Millisecond, gainMid)
	}
	assert.Equal(t, 8, l.allow(15, gainMid), "still off after the first cool-down length")
	for i := 0; i < ledgerCooldown; i++ {
		l.observe(1, 1, 1, 10*time.Millisecond, gainMid)
	}
	assert.Equal(t, 15, l.allow(15, gainMid))
}

func TestSpecLedger_keepsAWidthThatPays(t *testing.T) {
	l := ledgerWithPlain()
	for i := 0; i < 20; i++ {
		l.observe(1, 16, 12, 30*time.Millisecond, gainMid) // 12 tokens for 3 plain steps
	}
	assert.Equal(t, 15, l.allow(15, gainMid))
}

func TestSpecLedger_allStopped(t *testing.T) {
	l := ledgerWithPlain()
	for _, T := range []int{3, 5, 9, 16} {
		for i := 0; i < 4; i++ {
			l.observe(1, T, 1, 40*time.Millisecond, gainMid)
		}
	}
	assert.Zero(t, l.allow(15, gainMid), "every width loses: plain decoding until the cool-down ends")
}

func TestSpecLedger_manyRows(t *testing.T) {
	l := newSpecLedger()
	for i := 0; i < 5; i++ {
		l.observe(4, 1, 4, 20*time.Millisecond, gainMid) // 4 rows, one token each, 20 ms
	}
	for i := 0; i < 4; i++ {
		l.observe(4, 9, 8, 24*time.Millisecond, gainMid) // 8 tokens over 4 rows = 2 per row for 1.2 plain steps: pays
	}
	assert.Equal(t, 8, l.allow(8, gainMid))
}

func TestSpecLedger_bucketsAreSeparate(t *testing.T) {
	l := ledgerWithPlain()
	for i := 0; i < 4; i++ {
		l.observe(1, 16, 1, 40*time.Millisecond, gainLow) // hesitant drafts lose on a dear tile
		l.observe(1, 16, 14, 40*time.Millisecond, gainHigh)
	}
	assert.Equal(t, 8, l.allow(15, gainLow))
	assert.Equal(t, 15, l.allow(15, gainHigh), "confident drafts still pay for the same tile")
}

func TestGainBucket(t *testing.T) {
	assert.Equal(t, gainLow, gainBucket(0.5))
	assert.Equal(t, gainMid, gainBucket(2))
	assert.Equal(t, gainHigh, gainBucket(9))
}

func TestSpecLedger_knowsPlain(t *testing.T) {
	t.Run("only of the row counts that were measured", func(t *testing.T) {
		assert.False(t, newSpecLedger().knowsPlain(1))
		assert.True(t, ledgerWithPlain().knowsPlain(1))
		assert.False(t, ledgerWithPlain().knowsPlain(2))
	})
}
