package text

import (
	"encoding/binary"
	"fmt"
	"strings"
	"unicode/utf8"
)

// dartsTrie is a read-only port of darts-clone's DoubleArrayImpl
// (github.com/s-yata/darts-clone, include/darts.h), supporting exactly the
// commonPrefixSearch traversal SentencePiece's Normalizer needs. Ported
// byte-for-byte from the C++ source, not reverse-engineered from examples:
// darts-clone packs each trie node into one uint32 "unit" --
//
//	has_leaf(): bit 8
//	value():    low 31 bits (only meaningful when has_leaf() is true)
//	label():    low 8 bits, OR'd with the sign bit (matches a raw input byte
//	            0-255 for any real transition, since a transition's label
//	            never sets the sign bit)
//	offset():   (unit>>10), left-shifted by 8 more if bit 9 is set (darts-
//	            clone's variable-width offset packing)
//
// and commonPrefixSearch walks the array by XOR-ing node_pos with each
// input byte then with the resulting unit's offset(), exactly as
// DoubleArrayImpl::commonPrefixSearch does.
type dartsTrie struct {
	units []uint32
}

func newDartsTrie(blob []byte) (*dartsTrie, error) {
	if len(blob)%4 != 0 {
		return nil, fmt.Errorf("charsmap: trie blob length %d is not a multiple of 4", len(blob))
	}
	units := make([]uint32, len(blob)/4)
	for i := range units {
		units[i] = binary.LittleEndian.Uint32(blob[i*4 : i*4+4])
	}
	return &dartsTrie{units: units}, nil
}

func unitHasLeaf(u uint32) bool { return (u>>8)&1 == 1 }
func unitValue(u uint32) uint32 { return u & ((1 << 31) - 1) }
func unitLabel(u uint32) uint32 { return u & ((1 << 31) | 0xFF) }
func unitOffset(u uint32) uint32 {
	base := u >> 10
	if u&(1<<9) != 0 {
		return base << 8
	}
	return base
}

type trieMatch struct {
	length int
	value  uint32
}

// TODO: add comment
func (t *dartsTrie) commonPrefixSearch(key []byte) []trieMatch {
	if len(t.units) == 0 || len(key) == 0 {
		return nil
	}
	var matches []trieMatch
	nodePos := uint32(0)
	unit := t.units[nodePos]
	nodePos ^= unitOffset(unit)
	for i, b := range key {
		nodePos ^= uint32(b)
		if int(nodePos) >= len(t.units) {
			break
		}
		unit = t.units[nodePos]
		if unitLabel(unit) != uint32(b) {
			break
		}
		nodePos ^= unitOffset(unit)
		if unitHasLeaf(unit) {
			if int(nodePos) >= len(t.units) {
				break
			}
			matches = append(matches, trieMatch{length: i + 1, value: unitValue(t.units[nodePos])})
		}
	}
	return matches
}

// charsmapNormalizer is a port of SentencePiece's Normalizer
// (src/normalizer.cc/.h), applying the model's precompiled_charsmap: at
// each input position, the longest matching trie key is replaced by its
// associated string; an unmatched byte sequence falls back to passing one
// UTF-8 rune through unchanged (or U+FFFD for invalid UTF-8), exactly as
// Normalizer::NormalizePrefix does.
type charsmapNormalizer struct {
	trie       *dartsTrie
	normalized []byte // concatenated NUL-terminated replacement strings
}

// TODO: add comment
func newIdentityNormalizer() *charsmapNormalizer {
	return &charsmapNormalizer{trie: &dartsTrie{}}
}

// TODO: add comment
func newCharsmapNormalizer(blob []byte) (*charsmapNormalizer, error) {
	if len(blob) <= 4 {
		return nil, fmt.Errorf("charsmap: blob too short (%d bytes)", len(blob))
	}
	trieSize := binary.LittleEndian.Uint32(blob[:4])
	rest := blob[4:]
	if int64(trieSize) > int64(len(rest)) {
		return nil, fmt.Errorf("charsmap: trie size %d exceeds blob size %d", trieSize, len(rest))
	}
	trie, err := newDartsTrie(rest[:trieSize])
	if err != nil {
		return nil, err
	}
	normalized := rest[trieSize:]
	if len(normalized) == 0 || normalized[len(normalized)-1] != 0 {
		return nil, fmt.Errorf("charsmap: normalized string block must be NUL-terminated")
	}
	return &charsmapNormalizer{trie: trie, normalized: normalized}, nil
}

// TODO: add comment
func (n *charsmapNormalizer) normalizePrefix(input []byte) (string, int) {
	if len(input) == 0 {
		return "", 0
	}

	var longestLen int
	var longestVal uint32
	for _, m := range n.trie.commonPrefixSearch(input) {
		if m.length > longestLen {
			longestLen = m.length
			longestVal = m.value
		}
	}

	if longestLen == 0 || longestLen > len(input) || int(longestVal) >= len(n.normalized) {
		r, size := utf8.DecodeRune(input)
		if r == utf8.RuneError && size <= 1 {
			return "�", 1
		}
		return string(input[:size]), size
	}

	end := longestVal
	for int(end) < len(n.normalized) && n.normalized[end] != 0 {
		end++
	}
	return string(n.normalized[longestVal:end]), longestLen
}

// TODO: add comment
func (n *charsmapNormalizer) Normalize(input string, addDummyPrefix, removeExtraWhitespaces, escapeWhitespaces bool) string {
	if input == "" {
		return ""
	}
	data := []byte(input)

	if removeExtraWhitespaces {
		for len(data) > 0 {
			s, consumed := n.normalizePrefix(data)
			if s != " " {
				break
			}
			data = data[consumed:]
		}
	}
	if len(data) == 0 {
		return ""
	}

	spaceSymbol := " "
	if escapeWhitespaces {
		spaceSymbol = "▁"
	}

	var sb strings.Builder
	addWS := func() { sb.WriteString(spaceSymbol) }

	if addDummyPrefix {
		addWS()
	}

	isPrevSpace := removeExtraWhitespaces
	for len(data) > 0 {
		sp, consumed := n.normalizePrefix(data)
		if isPrevSpace {
			sp = strings.TrimLeft(sp, " ")
		}
		if sp != "" {
			for i := 0; i < len(sp); i++ {
				if sp[i] == ' ' {
					addWS()
				} else {
					sb.WriteByte(sp[i])
				}
			}
			isPrevSpace = strings.HasSuffix(sp, " ")
		}
		data = data[consumed:]
		if !removeExtraWhitespaces {
			isPrevSpace = false
		}
	}

	out := sb.String()
	if removeExtraWhitespaces {
		out = strings.TrimRight(out, spaceSymbol)
	}
	return out
}
