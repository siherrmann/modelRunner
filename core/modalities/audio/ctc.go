package audio

// CTCDecodeIDs turns the per-frame argmax token ids of a CTC head (computed on
// the device) into text: repeated ids collapse, blanks drop out and separate
// genuine repeats, and the remaining sub-word ids are detokenized.
func CTCDecodeIDs(ids []int32, vocab []string, blankID int) string {
	if len(ids) == 0 {
		return ""
	}

	var collapsed []int
	prevToken := -1

	for _, id := range ids {
		tok := int(id)
		if tok == blankID {
			prevToken = tok
			continue
		}
		if tok != prevToken {
			collapsed = append(collapsed, tok)
			prevToken = tok
		}
	}

	spDecoder := NewSentencePieceDecoder(vocab, blankID)
	return spDecoder.DecodeSubwordTokens(collapsed)
}
