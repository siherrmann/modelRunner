package eval

import (
	"fmt"
	"math/rand"
	"strings"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// needle.go: synthetic data of the endless-memory evaluation: unguessable personal facts stated inside a long realistic conversation,
// and a global corpus of fact sheets. Everything is generated from a seed; the facts are random syllable names and numbers a
// model cannot know.

var evalSyll = []string{"bra", "kel", "vor", "mi", "zan", "tho", "lu", "per", "dro", "fi", "gar", "nel", "quo", "sty", "wex", "yal", "cor", "han", "ju", "mal", "ros", "tev", "bin", "dak"}

func evalWord(r *rand.Rand, minSyl, maxSyl int) string {
	n := minSyl + r.Intn(maxSyl-minSyl+1)
	var sb strings.Builder
	for i := 0; i < n; i++ {
		sb.WriteString(evalSyll[r.Intn(len(evalSyll))])
	}
	s := sb.String()
	return strings.ToUpper(s[:1]) + s[1:]
}

func evalCode(r *rand.Rand) string {
	return fmt.Sprintf("%d%d%d%d-%c%c", r.Intn(10), r.Intn(10), r.Intn(10), r.Intn(10), 'A'+intconv.To[rune](r.Intn(26)), 'A'+intconv.To[rune](r.Intn(26)))
}

// NeedleFact is one fact stated in the conversation and a question about it.
type NeedleFact struct {
	Statement, Question string
	Expect              []string
	At                  float64 // fraction of the stream at which it is stated
}

// MakeNeedleFacts returns n unguessable personal facts with questions; they are spread over the stream at fractions in (0, 0.9).
func MakeNeedleFacts(seed int64, n int) []NeedleFact {
	r := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	var out []NeedleFact
	for i := 0; i < n; i++ {
		var f NeedleFact
		switch i % 16 {
		case 0:
			c := evalCode(r)
			f = NeedleFact{fmt.Sprintf("By the way, the access code of my storage locker is %s, please remember that.", c), "What is the access code of my storage locker?", []string{c}, 0}
		case 1:
			nm, age := evalWord(r, 2, 3), 3+r.Intn(12)
			f = NeedleFact{fmt.Sprintf("My neighbour's parrot is called %s and it is %d years old.", nm, age), "What is my neighbour's parrot called, and how old is it?", []string{nm, fmt.Sprint(age)}, 0}
		case 2:
			fl, city := fmt.Sprintf("%c%c%d", 'A'+intconv.To[rune](r.Intn(26)), 'A'+intconv.To[rune](r.Intn(26)), 100+r.Intn(900)), evalWord(r, 2, 3)
			f = NeedleFact{fmt.Sprintf("I booked flight %s to %s for next spring.", fl, city), "Which flight did I book, and to which city?", []string{fl, city}, 0}
		case 3:
			w, num := evalWord(r, 2, 2), 100+r.Intn(900)
			f = NeedleFact{fmt.Sprintf("The wifi password at my mother's house is %s%d.", w, num), "What is the wifi password at my mother's house?", []string{fmt.Sprintf("%s%d", w, num)}, 0}
		case 4:
			nm, room := evalWord(r, 2, 3), 10+r.Intn(80)
			f = NeedleFact{fmt.Sprintf("My new dentist is Dr. %s and the appointment is in room %d.", nm, room), "Who is my new dentist and in which room is the appointment?", []string{nm, fmt.Sprint(room)}, 0}
		case 5:
			nm, amt := evalWord(r, 2, 3), 200+r.Intn(7000)
			f = NeedleFact{fmt.Sprintf("I lent %d euros to my cousin %s last week.", amt, nm), "How much money did I lend and to whom?", []string{fmt.Sprint(amt), nm}, 0}
		case 6:
			d, hr := evalWord(r, 2, 3), 1+r.Intn(12)
			f = NeedleFact{fmt.Sprintf("My allergy tablets are named %s and I take one every %d hours.", d, hr), "What are my allergy tablets called, and how often do I take them?", []string{d, fmt.Sprint(hr)}, 0}
		case 7:
			st, pl := evalWord(r, 2, 3), 1+r.Intn(30)
			f = NeedleFact{fmt.Sprintf("My train home departs from the %s station, platform %d.", st, pl), "From which station and platform does my train home depart?", []string{st, fmt.Sprint(pl)}, 0}
		case 8:
			c := evalCode(r)
			f = NeedleFact{fmt.Sprintf("My bike lock combination is %s.", c), "What is my bike lock combination?", []string{c}, 0}
		case 9:
			nm, mo := evalWord(r, 2, 3), 2+r.Intn(30)
			f = NeedleFact{fmt.Sprintf("My sister's hamster is named %s and it is %d months old.", nm, mo), "What is my sister's hamster named, and how many months old is it?", []string{nm, fmt.Sprint(mo)}, 0}
		case 10:
			seat, city := fmt.Sprintf("%d%c", 1+r.Intn(40), 'A'+intconv.To[rune](r.Intn(6))), evalWord(r, 2, 3)
			f = NeedleFact{fmt.Sprintf("I reserved seat %s on the night train to %s.", seat, city), "Which seat did I reserve on the night train, and to which city?", []string{seat, city}, 0}
		case 11:
			w, n := evalWord(r, 2, 2), 1000+r.Intn(9000)
			f = NeedleFact{fmt.Sprintf("The door code at my office is %s%d.", w, n), "What is the door code at my office?", []string{fmt.Sprintf("%s%d", w, n)}, 0}
		case 12:
			nm, fl := evalWord(r, 2, 3), 2+r.Intn(20)
			f = NeedleFact{fmt.Sprintf("My physiotherapist is %s and the session is on floor %d.", nm, fl), "Who is my physiotherapist and on which floor is the session?", []string{nm, fmt.Sprint(fl)}, 0}
		case 13:
			nm, amt := evalWord(r, 2, 3), 300+r.Intn(900)
			f = NeedleFact{fmt.Sprintf("I owe my landlord %d euros, his name is %s.", amt, nm), "How much do I owe my landlord, and what is his name?", []string{fmt.Sprint(amt), nm}, 0}
		case 14:
			nm, per := evalWord(r, 2, 3), 1+r.Intn(5)
			f = NeedleFact{fmt.Sprintf("My vitamin pills are called %s and I take %d per day.", nm, per), "What are my vitamin pills called, and how many do I take per day?", []string{nm, fmt.Sprint(per)}, 0}
		default:
			stop, mi := evalWord(r, 2, 3), 1+r.Intn(58)
			f = NeedleFact{fmt.Sprintf("My bus to work leaves from the %s stop at minute %d past each hour.", stop, mi), "Which stop does my bus to work leave from, and at which minute past the hour?", []string{stop, fmt.Sprint(mi)}, 0}
		}
		f.At = 0.02 + 0.88*float64(i)/float64(max(n-1, 1))
		out = append(out, f)
	}
	return out
}

// FillerParagraphs splits a corpus into paragraphs of 40..160 words (realistic user messages) in order.
func FillerParagraphs(corpus string, seed int64) []string {
	r := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	words := strings.Fields(corpus)
	var out []string
	for i := 0; i < len(words); {
		n := 40 + r.Intn(121)
		end := min(i+n, len(words))
		out = append(out, strings.Join(words[i:end], " "))
		i = end
	}
	return out
}

var evalAcks = []string{"Understood.", "Thanks, noted.", "Okay, I have read that.", "Got it.", "Alright, anything else?"}

// StreamTurn is one scripted turn of the synthetic conversation: the user message and the assistant's scripted reply.
type StreamTurn struct{ User, Assistant string }

// BuildStream interleaves the facts into filler turns until the stream holds about the requested number of words
// (approx wordsPerToken tokens per word is the caller's business). paragraphs are consumed cyclically.
func BuildStream(paragraphs []string, facts []NeedleFact, targetWords int, seed int64) []StreamTurn {
	r := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	var turns []StreamTurn
	words := 0
	fi := 0
	for p := 0; words < targetWords; p++ {
		for fi < len(facts) && float64(words) >= facts[fi].At*float64(targetWords) {
			turns = append(turns, StreamTurn{facts[fi].Statement, "Okay, I will remember that."})
			words += len(strings.Fields(facts[fi].Statement))
			fi++
		}
		para := paragraphs[p%len(paragraphs)]
		turns = append(turns, StreamTurn{para, evalAcks[r.Intn(len(evalAcks))]})
		words += len(strings.Fields(para))
	}
	for ; fi < len(facts); fi++ {
		turns = append(turns, StreamTurn{facts[fi].Statement, "Okay, I will remember that."})
	}
	return turns
}

// StreamText renders turns in the Flint chat format (the assistant reply directly follows <|assistant|>).
func StreamText(turns []StreamTurn) string {
	var sb strings.Builder
	for _, t := range turns {
		sb.WriteString("<|user|>" + t.User + "<|assistant|>" + t.Assistant)
	}
	return sb.String()
}

// Sheet is a global fact sheet with a question about it.
type Sheet struct {
	ID, Text, Question string
	Expect             []string
}

var evalClasses = []string{"beta blocker", "loop diuretic", "macrolide antibiotic", "proton pump inhibitor", "statin", "anticoagulant", "antihistamine", "anticonvulsant", "opioid analgesic", "antifungal"}

// loneInteraction invents the interacting drug of a single sheet, which has no
// other sheet to name: a fresh word, never one of the sheets' own drugs.
func loneInteraction(r *rand.Rand, names map[string]bool) string {
	for {
		if d := evalWord(r, 3, 3); !names[d] {
			return d
		}
	}
}

// MakeSheets returns n synthetic drug fact sheets (names, doses, half-lives no model can know) with questions.
func MakeSheets(seed int64, n int) []Sheet {
	r := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	names := map[string]bool{}
	var drugs []string
	for len(drugs) < n {
		d := evalWord(r, 3, 3)
		if !names[d] {
			names[d] = true
			drugs = append(drugs, d)
		}
	}
	var out []Sheet
	for i, d := range drugs {
		class := evalClasses[r.Intn(len(evalClasses))]
		dose, half, egfr := 5*(2+r.Intn(60)), 2+r.Intn(46), 15+5*r.Intn(10)
		inter := loneInteraction(r, names)
		if n > 1 {
			inter = drugs[(i+1+r.Intn(n-1))%n]
		}
		code := fmt.Sprintf("PX-%d", 1000+r.Intn(9000))
		text := fmt.Sprintf("Drug monograph: %s\nClass: %s.\nThe maximum daily dose of %s is %d mg for adults.\nThe elimination half-life of %s is %d hours.\n"+
			"Patients with an eGFR below %d mL/min need a dose reduction of %s.\n%s must not be combined with %s because of additive toxicity.\n"+
			"Pharmacy protocol identifier: %s. Store %s below 25 degrees Celsius and protect it from light.",
			d, class, d, dose, d, half, egfr, d, d, inter, code, d)
		var q string
		var exp []string
		switch r.Intn(4) {
		case 0:
			q, exp = fmt.Sprintf("What is the maximum daily dose of %s for adults?", d), []string{fmt.Sprintf("%d mg", dose), fmt.Sprint(dose)}
		case 1:
			q, exp = fmt.Sprintf("What is the elimination half-life of %s?", d), []string{fmt.Sprintf("%d hours", half), fmt.Sprintf("%d h", half)}
		case 2:
			q, exp = fmt.Sprintf("According to the monograph of %s, which drug must %s not be combined with?", d, d), []string{inter}
		default:
			q, exp = fmt.Sprintf("What is the pharmacy protocol identifier of %s?", d), []string{code}
		}
		out = append(out, Sheet{ID: strings.ToLower(d) + ".txt", Text: text, Question: q, Expect: exp})
	}
	return out
}

// EvalAny reports whether the answer contains any of the alternatives of every expected fact: expect entries are alternatives of ONE
// fact for sheets (dose as "N mg" or "N"), so a single match is enough there; use EvalMatch for lists of required facts.
func EvalAny(answer string, alternatives []string) bool {
	a := strings.ToLower(answer)
	for _, x := range alternatives {
		if strings.Contains(a, strings.ToLower(x)) {
			return true
		}
	}
	return false
}

// EvalNorm lower-cases an answer and drops thousands separators and markdown emphasis, so "€6,215" matches 6215.
func EvalNorm(s string) string {
	return strings.NewReplacer(",", "", "*", "", "_", "", "‑", "-", "’", "'").Replace(strings.ToLower(s))
}

// EvalAll reports whether every expected fact is in the (normalised) answer.
func EvalAll(answer string, expect []string) bool {
	a := EvalNorm(answer)
	for _, x := range expect {
		if !strings.Contains(a, EvalNorm(x)) {
			return false
		}
	}
	return true
}

// EvalAnyNorm is EvalAny on normalised text.
func EvalAnyNorm(answer string, alternatives []string) bool {
	return EvalAny(EvalNorm(answer), func() []string {
		out := make([]string, len(alternatives))
		for i, a := range alternatives {
			out[i] = EvalNorm(a)
		}
		return out
	}())
}

// EvalMatch reports whether the answer contains every expected fact.
func EvalMatch(answer string, expect []string) bool {
	l := strings.ToLower(answer)
	for _, e := range expect {
		hit := false
		for _, alt := range strings.Split(strings.ToLower(e), "|") {
			if strings.Contains(l, alt) {
				hit = true
				break
			}
		}
		if !hit {
			return false
		}
	}
	return true
}
