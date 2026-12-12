package model

// Speech is one call of CreateSpeech: Text spoken by Voice. Create fills PCM
// and SampleRate.
//
// Validation tags: cre (synthesise).
//
// Parameters:
//   - Model: the id of a loaded KIND_SPEECH model.
//   - Text: what to say.
//   - Voice: a voice of the model (ListVoice; "" = its default).
//   - Temperature, Seed: the noise of the flow (negative Temperature: the
//     checkpoint's own recommendation) and its seed.
//   - PCM, SampleRate: the audio, mono float samples in [-1, 1] (filled by
//     create).
type Speech struct {
	Model       string    `json:"model" cre:"min1"`
	Text        string    `json:"text" cre:"min1"`
	Voice       string    `json:"voice,omitempty"`
	Temperature float32   `json:"temperature,omitempty"`
	Seed        int64     `json:"seed,omitempty"`
	PCM         []float32 `json:"pcm,omitempty"`
	SampleRate  int       `json:"sampleRate,omitempty"`
}

// AudioChunk is one streamed piece of a Speech: the samples of one text
// chunk (roughly a sentence) as soon as they are synthesised.
type AudioChunk struct {
	Chunk int       `json:"chunk"`
	PCM   []float32 `json:"pcm"`
}

// Voice is a voice a speech model speaks with.
type Voice struct {
	Name string `json:"name"`
}

// VoiceFilter narrows ListVoice.
//
// Validation tags: lst (list).
//
// Parameters:
//   - Model: the id of a loaded KIND_SPEECH model.
type VoiceFilter struct {
	Model string `json:"model" lst:"min1"`
}
