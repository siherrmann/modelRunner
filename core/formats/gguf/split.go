package gguf

import (
	"fmt"
	"strings"
)

// JoinDraft adds the blocks of a multi-token-prediction head that lies in a file of its own ("mtp-<name>.gguf"). The configuration of that file
// describes the model with the head, its other tensors are copies of the model's own.
func (r *Reader) JoinDraft(path string) error {
	draft, err := openFile(path, false)
	if err != nil {
		return fmt.Errorf("draft head: %w", err)
	}
	r.parts = append(r.parts, draft) // closes it with r
	arch, _ := r.GetMetadataString("general.architecture")
	if other, _ := draft.GetMetadataString("general.architecture"); other != arch {
		return fmt.Errorf("draft head: %s belongs to a model of the architecture %q, not %q", path, other, arch)
	}
	layers, _ := draft.GetMetadataUint32(arch + ".nextn_predict_layers")
	blocks, _ := draft.GetMetadataUint32(arch + ".block_count")
	if own, _ := r.GetMetadataUint32(arch + ".block_count"); layers == 0 || blocks != own+layers {
		return fmt.Errorf("draft head: %s has %d draft layers in %d, the model has %d layers", path, layers, blocks, own)
	}
	for _, key := range []string{"embedding_length", "vocab_size"} {
		want, _ := r.GetMetadataUint32(arch + "." + key)
		if got, _ := draft.GetMetadataUint32(arch + "." + key); got != want {
			return fmt.Errorf("draft head: %s has %s %d, the model %d", path, key, got, want)
		}
	}
	if r.partOf == nil {
		r.partOf = make(map[string]*Reader)
	}
	for _, t := range draft.tensorList {
		if l, ok := parseLayerIndex(t.Name); !ok || l < int(blocks-layers) {
			continue
		}
		if r.HasTensor(t.Name) {
			return fmt.Errorf("draft head: the model already has %s", t.Name)
		}
		r.tensorList = append(r.tensorList, t)
		r.tensors[t.Name], r.partOf[t.Name] = t, draft
	}
	for _, key := range []string{".block_count", ".nextn_predict_layers"} {
		r.metadata[arch+key] = draft.metadata[arch+key]
	}
	return nil
}

// openParts merges the tensors of a split model ("<name>-00001-of-0000N.gguf") into the reader of its first file, which holds the metadata.
func (r *Reader) openParts(directDisk bool) error {
	count, _ := r.GetMetadataUint32("split.count")
	if count < 2 {
		return nil
	}
	if no, _ := r.GetMetadataUint32("split.no"); no != 0 {
		return fmt.Errorf("this is part %d of a split model, open its first file", no+1)
	}
	base, ok := strings.CutSuffix(r.Path(), fmt.Sprintf("-00001-of-%05d.gguf", count))
	if !ok {
		return fmt.Errorf("%s is the first of %d files, but is not named <name>-00001-of-%05d.gguf", r.Path(), count, count)
	}
	r.partOf = make(map[string]*Reader)
	for n := uint32(2); n <= count; n++ {
		part, err := openFile(fmt.Sprintf("%s-%05d-of-%05d.gguf", base, n, count), directDisk)
		if err != nil {
			return fmt.Errorf("part %d of %d: %w", n, count, err)
		}
		r.parts = append(r.parts, part)
		for _, t := range part.tensorList {
			if r.HasTensor(t.Name) {
				return fmt.Errorf("part %d of %d repeats tensor %q", n, count, t.Name)
			}
			r.tensorList = append(r.tensorList, t)
			r.tensors[t.Name], r.partOf[t.Name] = t, part
		}
	}
	if want, ok := r.GetMetadataUint64("split.tensors.count"); ok && want != uint64(len(r.tensorList)) {
		return fmt.Errorf("the %d files hold %d tensors, not %d", count, len(r.tensorList), want)
	}
	return nil
}
