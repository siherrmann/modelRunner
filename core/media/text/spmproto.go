package text

import (
	"fmt"
	"math"

	"google.golang.org/protobuf/encoding/protowire"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// spmPiece is one entry of a SentencePiece model's vocabulary.
// Type values match ModelProto.SentencePiece.Type: 1=NORMAL, 2=UNKNOWN,
// 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE.
type spmPiece struct {
	Piece string
	Score float32
	Type  int32
}

// spmModel is the subset of a SentencePiece .model file's ModelProto this
// package needs: the vocabulary, the special-token ids and byte-fallback
// flag from TrainerSpec, and the normalization rule from NormalizerSpec.
type spmModel struct {
	Pieces []spmPiece

	ModelType    int32 // 1=UNIGRAM, 2=BPE, 3=WORD, 4=CHAR (TrainerSpec.ModelType)
	ByteFallback bool
	UnkID        int32
	BosID        int32
	EosID        int32
	PadID        int32

	PrecompiledCharsmap    []byte
	AddDummyPrefix         bool
	RemoveExtraWhitespaces bool
	EscapeWhitespaces      bool
}

// TODO: add comment
func parseSPMModel(data []byte) (*spmModel, error) {
	m := &spmModel{
		ModelType:              1,
		UnkID:                  0,
		BosID:                  1,
		EosID:                  2,
		PadID:                  -1,
		AddDummyPrefix:         true,
		RemoveExtraWhitespaces: true,
		EscapeWhitespaces:      true,
	}
	for len(data) > 0 {
		num, typ, n := protowire.ConsumeTag(data)
		if n < 0 {
			return nil, fmt.Errorf("spm: bad top-level tag: %w", protowire.ParseError(n))
		}
		data = data[n:]

		switch num {
		case 1:
			v, n := protowire.ConsumeBytes(data)
			if n < 0 {
				return nil, fmt.Errorf("spm: bad pieces entry: %w", protowire.ParseError(n))
			}
			data = data[n:]
			p, err := parseSPMPiece(v)
			if err != nil {
				return nil, err
			}
			m.Pieces = append(m.Pieces, p)
		case 2:
			v, n := protowire.ConsumeBytes(data)
			if n < 0 {
				return nil, fmt.Errorf("spm: bad trainer_spec: %w", protowire.ParseError(n))
			}
			data = data[n:]
			if err := parseSPMTrainerSpec(v, m); err != nil {
				return nil, err
			}
		case 3:
			v, n := protowire.ConsumeBytes(data)
			if n < 0 {
				return nil, fmt.Errorf("spm: bad normalizer_spec: %w", protowire.ParseError(n))
			}
			data = data[n:]
			if err := parseSPMNormalizerSpec(v, m); err != nil {
				return nil, err
			}
		default:
			n := protowire.ConsumeFieldValue(num, typ, data)
			if n < 0 {
				return nil, fmt.Errorf("spm: bad top-level field %d: %w", num, protowire.ParseError(n))
			}
			data = data[n:]
		}
	}
	return m, nil
}

func parseSPMPiece(data []byte) (spmPiece, error) {
	p := spmPiece{Type: 1}
	for len(data) > 0 {
		num, typ, n := protowire.ConsumeTag(data)
		if n < 0 {
			return p, fmt.Errorf("spm: bad piece tag: %w", protowire.ParseError(n))
		}
		data = data[n:]

		switch num {
		case 1:
			v, n := protowire.ConsumeBytes(data)
			if n < 0 {
				return p, fmt.Errorf("spm: bad piece.piece: %w", protowire.ParseError(n))
			}
			p.Piece = string(v)
			data = data[n:]
		case 2:
			v, n := protowire.ConsumeFixed32(data)
			if n < 0 {
				return p, fmt.Errorf("spm: bad piece.score: %w", protowire.ParseError(n))
			}
			p.Score = math.Float32frombits(v)
			data = data[n:]
		case 3:
			v, n := protowire.ConsumeVarint(data)
			if n < 0 {
				return p, fmt.Errorf("spm: bad piece.type: %w", protowire.ParseError(n))
			}
			p.Type = intconv.Wrap[int32](v)
			data = data[n:]
		default:
			n := protowire.ConsumeFieldValue(num, typ, data)
			if n < 0 {
				return p, fmt.Errorf("spm: bad piece field %d: %w", num, protowire.ParseError(n))
			}
			data = data[n:]
		}
	}
	return p, nil
}

func parseSPMTrainerSpec(data []byte, m *spmModel) error {
	for len(data) > 0 {
		num, typ, n := protowire.ConsumeTag(data)
		if n < 0 {
			return fmt.Errorf("spm: bad trainer_spec tag: %w", protowire.ParseError(n))
		}
		data = data[n:]

		switch num {
		case 3:
			v, n := protowire.ConsumeVarint(data)
			if n < 0 {
				return fmt.Errorf("spm: bad trainer_spec.model_type: %w", protowire.ParseError(n))
			}
			m.ModelType = intconv.Wrap[int32](v)
			data = data[n:]
		case 35:
			v, n := protowire.ConsumeVarint(data)
			if n < 0 {
				return fmt.Errorf("spm: bad trainer_spec.byte_fallback: %w", protowire.ParseError(n))
			}
			m.ByteFallback = v != 0
			data = data[n:]
		case 40:
			v, n := protowire.ConsumeVarint(data)
			if n < 0 {
				return fmt.Errorf("spm: bad trainer_spec.unk_id: %w", protowire.ParseError(n))
			}
			m.UnkID = intconv.Wrap[int32](v)
			data = data[n:]
		case 41:
			v, n := protowire.ConsumeVarint(data)
			if n < 0 {
				return fmt.Errorf("spm: bad trainer_spec.bos_id: %w", protowire.ParseError(n))
			}
			m.BosID = intconv.Wrap[int32](v)
			data = data[n:]
		case 42:
			v, n := protowire.ConsumeVarint(data)
			if n < 0 {
				return fmt.Errorf("spm: bad trainer_spec.eos_id: %w", protowire.ParseError(n))
			}
			m.EosID = intconv.Wrap[int32](v)
			data = data[n:]
		case 43:
			v, n := protowire.ConsumeVarint(data)
			if n < 0 {
				return fmt.Errorf("spm: bad trainer_spec.pad_id: %w", protowire.ParseError(n))
			}
			m.PadID = intconv.Wrap[int32](v)
			data = data[n:]
		default:
			n := protowire.ConsumeFieldValue(num, typ, data)
			if n < 0 {
				return fmt.Errorf("spm: bad trainer_spec field %d: %w", num, protowire.ParseError(n))
			}
			data = data[n:]
		}
	}
	return nil
}

func parseSPMNormalizerSpec(data []byte, m *spmModel) error {
	for len(data) > 0 {
		num, typ, n := protowire.ConsumeTag(data)
		if n < 0 {
			return fmt.Errorf("spm: bad normalizer_spec tag: %w", protowire.ParseError(n))
		}
		data = data[n:]

		switch num {
		case 2:
			v, n := protowire.ConsumeBytes(data)
			if n < 0 {
				return fmt.Errorf("spm: bad normalizer_spec.precompiled_charsmap: %w", protowire.ParseError(n))
			}
			m.PrecompiledCharsmap = v
			data = data[n:]
		case 3:
			v, n := protowire.ConsumeVarint(data)
			if n < 0 {
				return fmt.Errorf("spm: bad normalizer_spec.add_dummy_prefix: %w", protowire.ParseError(n))
			}
			m.AddDummyPrefix = v != 0
			data = data[n:]
		case 4:
			v, n := protowire.ConsumeVarint(data)
			if n < 0 {
				return fmt.Errorf("spm: bad normalizer_spec.remove_extra_whitespaces: %w", protowire.ParseError(n))
			}
			m.RemoveExtraWhitespaces = v != 0
			data = data[n:]
		case 5:
			v, n := protowire.ConsumeVarint(data)
			if n < 0 {
				return fmt.Errorf("spm: bad normalizer_spec.escape_whitespaces: %w", protowire.ParseError(n))
			}
			m.EscapeWhitespaces = v != 0
			data = data[n:]
		default:
			n := protowire.ConsumeFieldValue(num, typ, data)
			if n < 0 {
				return fmt.Errorf("spm: bad normalizer_spec field %d: %w", num, protowire.ParseError(n))
			}
			data = data[n:]
		}
	}
	return nil
}
