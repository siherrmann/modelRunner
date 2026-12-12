package resolver

// fakeProvider is a tiny in-memory TensorKeyProvider.
type fakeProvider struct {
	names []string
}

func (f *fakeProvider) HasTensor(name string) bool {
	for _, n := range f.names {
		if n == name {
			return true
		}
	}
	return false
}

func (f *fakeProvider) TensorNames() []string {
	return f.names
}
