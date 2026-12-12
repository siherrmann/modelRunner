package entities

// Span is one entity found in a text: byte offsets [Start, End) into that text, the label and the probability.
type Span struct {
	Start, End int
	Label      string
	Score      float32
}

// Options of Open. Only Dir is required.
type Options struct {
	// Platform is "auto" (default), "cpu", "rocm", "cuda" or "metal".
	Platform string
	// Dir is the gliner-x-base folder (Hugging Face layout with gliner_config.json).
	Dir string
	// Labels are the entity classes asked for; nil: DefaultLabels.
	Labels []string
	// Threshold is the minimum probability of a span; 0: DefaultThreshold.
	Threshold float32
	// Batch is passed to the packed batching of the pipeline (zero value: its defaults).
	Batch BatchOptions
}

// DefaultLabels are the nine labels of the W30 study, in English (they work for German text, W30/W34).
var DefaultLabels = []string{"person", "organization", "location", "date", "law or legal norm", "legal concept",
	"software or technology", "concept or term", "document"}

// DefaultThreshold is the entity threshold of W30/W34.
const DefaultThreshold float32 = 0.45
