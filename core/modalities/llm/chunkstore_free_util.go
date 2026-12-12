package llm

import "github.com/siherrmann/modelrunner/core/media/text"

func samplingGreedy() text.SamplingConfig { return text.SamplingConfig{Temperature: 0, TopP: 1} }
