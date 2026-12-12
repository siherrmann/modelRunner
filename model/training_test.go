package model

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestParseLRSchedule(t *testing.T) {
	for in, want := range map[string]LRSchedule{"": LR_SCHEDULE_COSINE, "cosine": LR_SCHEDULE_COSINE, "constant": LR_SCHEDULE_CONSTANT} {
		got, err := ParseLRSchedule(in)
		require.NoError(t, err)
		require.Equal(t, want, got)
	}
	_, err := ParseLRSchedule("linear")
	require.Error(t, err)
	require.Equal(t, LR_SCHEDULE_COSINE, DefaultTrainOptions().Schedule)
}
