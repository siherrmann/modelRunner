package templates

// mockLookup is a tiny in-memory TokenLookup fake.
type mockLookup map[string]int32

func (m mockLookup) LookupToken(token string) int32 {
	if id, ok := m[token]; ok {
		return id
	}
	return -1
}

// recordingTemplate is a tiny single-turn ChatTemplate fake that records the
// prompt it was asked to format. The generated mockery mocks cannot be used
// here because package mocks imports package templates (import cycle).
type recordingTemplate struct {
	got string
}

func (r *recordingTemplate) Name() string { return "recording" }

func (r *recordingTemplate) Format(prompt string) string {
	r.got = prompt
	return "formatted:" + prompt
}
