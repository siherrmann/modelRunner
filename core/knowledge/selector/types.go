package selector

// Candidate is one atom offered to the selection: an opaque ID (echoed back) and the text exactly as the model should read it. If the reader should see a label line
// ("path:line - heading") the caller puts it into Text (the evaluated selection reads "label\ntext").
type Candidate struct {
	ID   string
	Text string
}

// Selected is one candidate of the result, best first.
type Selected struct {
	ID     string  // Candidate.ID
	Index  int     // 0-based index in the candidate list given to Select (the order the caller ranked them in, "R0")
	Rank   int     // 1-based rank of the selection (1: the model's first choice)
	Weight float64 // the attention score of the candidate (the device-side reduction of the configured layers / heads)
}

// Defaults of the evaluated selection (baseline/Speed-report.md).
const (
	DefaultMaxCandidates = 30  // pool size: the first 30 of the R0 order
	DefaultAtomCapTokens = 128 // shorter caps (64, 96) lost Top-1, longer ones (192, 256) cost 18 % prefill time for no gain
	DefaultNLast         = 4   // question rows counted when the config does not say
)

// Config is the model configuration of the selection: which layers / heads are read and how the device reduces them. It is the JSON format of chosen.json of the Attn
// experiments (unknown fields, e.g. "layers" and "cap", are ignored), so existing files work unchanged.
type Config struct {
	Name   string               `json:"name,omitempty"`
	Weight [][]float32          `json:"weight"`            // [layer slot][head]: the weight of every head in the reduced score (slots = AttnMassRequest.Layers order)
	Group  int                  `json:"group"`             // 0: all question rows, 1: the last NLast rows
	Renorm bool                 `json:"renorm"`            // denominator over the blocks only (BOS / separator / question mass removed)
	LenExp float32              `json:"len_exp"`           // block-length exponent of the normalisation
	Orders []string             `json:"orders,omitempty"`  // empty or ["orig"]: the selection runs ONE prefill in the given order
	NLast  int                  `json:"n_last"`            // 0: DefaultNLast
	Scale  map[string][]float32 `json:"scale,omitempty"`   // "orig": per-candidate factor of the reduced vector (position-bias calibration)
	FuseR0 bool                 `json:"fuse_r0,omitempty"` // fuse the ranking with the input rank (RRF k=60)
	// Signature, when set, must equal llm.ModelFileSignature of the model (a config of another model file is refused).
	Signature string `json:"signature,omitempty"`
	Note      string `json:"note,omitempty"`
}
