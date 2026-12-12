package cli

// Verb is the first word of a command line. The resource verbs are followed
// by a kind and its key (VERB KIND [KEY]); a direct verb is a workflow of its
// own and takes its argument itself (VERB [ARG]).
type Verb string

// The verbs, in the order of the help.
const (
	Create   Verb = "create"
	Update   Verb = "update"
	Delete   Verb = "delete"
	Get      Verb = "get"
	List     Verb = "list"
	Activate Verb = "activate"
	Count    Verb = "count"
	Evaluate Verb = "evaluate"
	Learn    Verb = "learn"
	Bench    Verb = "bench"
	Run      Verb = "run"
	Freeze   Verb = "freeze"
	Judge    Verb = "judge"
	Export   Verb = "export"
	Resume   Verb = "resume"
	Rollback Verb = "rollback"
	Chat     Verb = "chat"
)

// Verbs are all verbs in the order of the help.
var Verbs = []Verb{Create, Update, Delete, Get, List, Activate, Count, Evaluate, Learn, Bench, Run, Freeze, Judge, Export, Resume, Rollback, Chat}

// Group is a group of verbs in the help (a cobra group).
type Group struct {
	ID    string
	Title string
	Verbs []Verb
}

// Groups are the groups of the help, in their order: what every resource has,
// the verbs some resources have, and the direct verbs.
var Groups = []Group{
	{ID: "crud", Title: "Resources (VERB KIND [KEY]):", Verbs: []Verb{Create, Update, Delete, Get, List}},
	{ID: "verbs", Title: "Verbs of a resource (VERB KIND [KEY]):", Verbs: []Verb{Activate, Count, Evaluate, Learn, Bench, Run, Freeze, Judge, Export, Resume, Rollback}},
	{ID: "direct", Title: "Workflows (VERB [ARG]):", Verbs: []Verb{Chat}},
}

// verbInfo is what the help says of a verb and how a result without an
// object of its own reads.
type verbInfo struct {
	short string
	past  string
}

// verbs are the help line and the past tense of every verb.
var verbs = map[Verb]verbInfo{
	Create:   {"Create a resource: run a model, train an adapter, add to the memory", "created"},
	Update:   {"Change a resource", "updated"},
	Delete:   {"Delete a resource", "deleted"},
	Get:      {"Show one resource", "got"},
	List:     {"List resources", "listed"},
	Activate: {"Make a resource the active one", "activated"},
	Count:    {"Count the parts of a resource", "counted"},
	Evaluate: {"Score a resource against held-out data", "evaluated"},
	Learn:    {"Learn a resource from new data, keeping what it knew", "learned"},
	Bench:    {"Measure the speed of a resource", "benched"},
	Run:      {"Run a resource once", "ran"},
	Freeze:   {"Freeze the state of a resource", "froze"},
	Judge:    {"Judge a resource good or bad", "judged"},
	Export:   {"Write a resource out", "exported"},
	Resume:   {"Resume an interrupted resource", "resumed"},
	Rollback: {"Roll a resource back to its previous state", "rolled back"},
	Chat:     {"Chat with a language model on the terminal", "chatted"},
}

// Short is the line the help shows for v.
func (v Verb) Short() string { return verbs[v].short }

// Past is v in the past tense, as a result without an object reads
// ("deleted principal team").
func (v Verb) Past() string { return verbs[v].past }

// Group is the ID of the help group of v, "" for a word that is no verb.
func (v Verb) Group() string {
	for _, g := range Groups {
		for _, w := range g.Verbs {
			if w == v {
				return g.ID
			}
		}
	}
	return ""
}

// Direct reports whether v is a workflow that takes no kind.
func (v Verb) Direct() bool { return v.Group() == "direct" }
