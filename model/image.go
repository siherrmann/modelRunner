package model

// Image is one call of CreateImage: a picture generated from Prompt. Create
// fills PNG.
//
// Validation tags: cre (generate the image).
//
// Parameters:
//   - Model: the id of a loaded KIND_IMAGE model.
//   - Prompt, Negative: what to draw and what to keep out of it.
//   - Width, Height, Steps, GuidanceScale, Seed, Scheduler: the size, the
//     denoising steps, the classifier-free guidance, the noise seed and the
//     scheduler (0 and "" take the checkpoint's defaults).
//   - ControlImage, ControlScale: the hint image of the model's ControlNet and
//     its strength (nil keeps the ControlNet's own; 0 disables it).
//   - PNG: the image, PNG encoded (filled by create).
type Image struct {
	Model         string   `json:"model" cre:"min1"`
	Prompt        string   `json:"prompt" cre:"min1"`
	Negative      string   `json:"negative,omitempty"`
	Width         int      `json:"width,omitempty" cre:"min0"`
	Height        int      `json:"height,omitempty" cre:"min0"`
	Steps         int      `json:"steps,omitempty" cre:"min0"`
	GuidanceScale float32  `json:"guidanceScale,omitempty" cre:"min0"`
	Seed          int64    `json:"seed,omitempty"`
	Scheduler     string   `json:"scheduler,omitempty"`
	ControlImage  string   `json:"controlImage,omitempty"`
	ControlScale  *float32 `json:"controlScale,omitempty"`
	PNG           []byte   `json:"png,omitempty"`
}

// ImageStep is one streamed denoising step of CreateImage.
type ImageStep struct {
	Step  int `json:"step"`
	Steps int `json:"steps"`
}
