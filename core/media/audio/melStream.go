package audio

import (
	"context"
	"fmt"
)

// MelStream is the streaming form of AudioProcessor.Process: PCM arrives in
// chunks and every log-mel frame comes out once, as soon as its window is
// complete, equal to the frame Process computes for the whole recording.
//
// With centred framing frame f covers the samples from f*HopLength-lead to
// f*HopLength-lead+WinLength (lead = AudioProcessor.centerLead), so it is
// final once that many samples arrived; the last frames, whose windows reach
// past the recording, are the ones the final Feed pads with zeros. Only a
// front end without whole-utterance statistics can stream: per-feature
// normalisation and the RMS gain need the whole recording.
type MelStream struct {
	ap *AudioProcessor

	// hist holds the samples from absolute index histStart on: the windows of
	// the frames still to come and the one sample before them that
	// pre-emphasis needs. Indices below zero are the zeros of the centring.
	hist      []float32
	histStart int
	samples   int
	emitted   int
	done      bool
}

// NewMelStream returns a stream over ap. ap must not normalise per feature,
// apply an RMS gain or compand: those depend on the whole recording.
func NewMelStream(ap *AudioProcessor) (*MelStream, error) {
	if ap.Normalize || ap.RMSNormalizeTarget != 0 || ap.Compand {
		return nil, fmt.Errorf("audio: a mel stream needs a front end without whole-utterance statistics (normalize %v, rms target %v, compand %v)",
			ap.Normalize, ap.RMSNormalizeTarget, ap.Compand)
	}
	lead := ap.centerLead()
	return &MelStream{ap: ap, hist: make([]float32, lead+1), histStart: -lead - 1}, nil
}

// Feed appends pcm and returns the frames that became final, frame-major
// ([frames][NMels]). isFinal ends the recording: the remaining frames up to
// the n/HopLength of the whole recording come out and the stream is done.
func (s *MelStream) Feed(ctx context.Context, pcm []float32, isFinal bool) ([][]float32, error) {
	if s.done {
		return nil, fmt.Errorf("audio: mel stream already ended")
	}
	ap := s.ap
	s.hist = append(s.hist, pcm...)
	s.samples += len(pcm)
	lead, hop, win := ap.centerLead(), ap.HopLength, ap.WinLength

	ready := s.samples / hop
	if !isFinal {
		// frame f is final once f*hop - lead + win <= samples
		complete := 0
		if s.samples+lead-win >= 0 {
			complete = (s.samples+lead-win)/hop + 1
		}
		ready = min(ready, complete)
	}
	s.done = isFinal
	count := ready - s.emitted
	if count <= 0 {
		return nil, nil
	}

	// frame s.emitted starts at absolute sample s.emitted*hop - lead, one past the first sample of hist
	mel, err := ap.melFrames(s.hist, 1, count, 1, false)
	if err != nil {
		return nil, err
	}
	out := make([][]float32, count)
	for f := range out {
		row := make([]float32, ap.NMels)
		for m := range row {
			row[m] = mel[m][f]
		}
		out[f] = row
	}

	s.emitted = ready
	next := ready*hop - lead - 1
	s.hist = append([]float32(nil), s.hist[next-s.histStart:]...)
	s.histStart = next
	return out, nil
}
