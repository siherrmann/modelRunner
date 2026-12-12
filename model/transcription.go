package model

// Transcription is one call of CreateTranscription: the text spoken in Audio.
// Create fills Text.
//
// Validation tags: cre (transcribe).
//
// Parameters:
//   - Model: the id of a loaded KIND_TRANSCRIPTION model.
//   - Audio: a WAV or MP3 file.
//   - Language: the locale of the speech ("en-US", "fr"; "" = the model's
//     default) for models that take one.
//   - Text: the transcript (filled by create).
type Transcription struct {
	Model    string `json:"model" cre:"min1"`
	Audio    string `json:"audio" cre:"min1"`
	Language string `json:"language,omitempty"`
	Text     string `json:"text"`
}
