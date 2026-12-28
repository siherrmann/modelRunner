package llm

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core"
	"github.com/siherrmann/modelrunner/core/media/text"
)

var _ = fmt.Sprintf

func writeGGUFStr(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	buf.WriteString(s)
}

func createTestGGUF(t *testing.T, meta map[string]any, tensors []struct {
	Name string
	Dims []uint64
	Type uint32
	Data []byte
}) []byte {
	t.Helper()

	headerBuf := new(bytes.Buffer)
	_ = binary.Write(headerBuf, binary.LittleEndian, uint32(0x46554747))
	_ = binary.Write(headerBuf, binary.LittleEndian, uint32(3))
	_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(meta)))

	for k, v := range meta {
		writeGGUFStr(headerBuf, k)
		switch val := v.(type) {
		case uint32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(4))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case float32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(6))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		case string:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(8))
			writeGGUFStr(headerBuf, val)
		case []string:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(8))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, s := range val {
				writeGGUFStr(headerBuf, s)
			}
		case bool:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(7))
			if val {
				headerBuf.WriteByte(1)
			} else {
				headerBuf.WriteByte(0)
			}
		case []bool:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(7))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, bv := range val {
				if bv {
					headerBuf.WriteByte(1)
				} else {
					headerBuf.WriteByte(0)
				}
			}
		case []uint32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(4))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, u := range val {
				_ = binary.Write(headerBuf, binary.LittleEndian, u)
			}
		case []uint64:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(10))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, u := range val {
				_ = binary.Write(headerBuf, binary.LittleEndian, u)
			}
		case []int32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(5))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, u := range val {
				_ = binary.Write(headerBuf, binary.LittleEndian, u)
			}
		case []float32:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(9))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(6))
			_ = binary.Write(headerBuf, binary.LittleEndian, uint64(len(val)))
			for _, f := range val {
				_ = binary.Write(headerBuf, binary.LittleEndian, f)
			}
		case uint64:
			_ = binary.Write(headerBuf, binary.LittleEndian, uint32(10))
			_ = binary.Write(headerBuf, binary.LittleEndian, val)
		default:
			require.Failf(t, "unexpected", "unsupported meta type %T", v)
		}
	}

	var tensorOffset uint64
	var tensorDataBuf bytes.Buffer
	for _, tInfo := range tensors {
		writeGGUFStr(headerBuf, tInfo.Name)
		_ = binary.Write(headerBuf, binary.LittleEndian, uint32(len(tInfo.Dims)))
		for _, d := range tInfo.Dims {
			_ = binary.Write(headerBuf, binary.LittleEndian, d)
		}
		_ = binary.Write(headerBuf, binary.LittleEndian, tInfo.Type)
		_ = binary.Write(headerBuf, binary.LittleEndian, tensorOffset)

		tensorDataBuf.Write(tInfo.Data)
		tensorOffset += uint64(len(tInfo.Data))
	}

	headerBytes := headerBuf.Bytes()
	alignment := 32
	padding := (alignment - (len(headerBytes) % alignment)) % alignment
	headerBytes = append(headerBytes, make([]byte, padding)...)

	return append(headerBytes, tensorDataBuf.Bytes()...)
}

func TestModelRunner_Close(t *testing.T) {
	t.Run("closes a runner holding resources and reads its accessors", func(t *testing.T) {
		g, err := gpuer.New(gpuer.PLATFORM_CPU)
		assert.NoError(t, err)
		defer g.Close()

		dBuf, _ := g.Driver.Alloc(1024)
		defer g.Driver.Free(dBuf)

		mr := &ModelRunner{
			Gpuer:          g,
			Platform:       gpuer.PLATFORM_CPU,
			OffloadStorage: core.OFFLOAD_RAM,
			dHidden:        dBuf,
			residentLayers: []backend.DevicePtr{dBuf},
		}

		assert.Nil(t, mr.TokenEmbdPtr())
		assert.Equal(t, 0, int(mr.TokenEmbdQuantType()))
		assert.Nil(t, mr.PackedLayers())
		assert.Nil(t, mr.FinalNormPtr())
		assert.Nil(t, mr.LMHeadPtr())
		assert.Nil(t, mr.PLEEmbedder())

		assert.NoError(t, mr.Close())
	})

	t.Run("releases resources", func(t *testing.T) {
		t.Run("a loaded runner releases everything and cancels its context", func(t *testing.T) {
			mr := loadMultiLayer(t, writeMultiLayerLlamaGGUF(t, 2), RunnerOptions{Platform: gpuer.PLATFORM_CPU})
			cancelled := false
			mr.closeCancel = func() { cancelled = true }
			_, err := mr.GenerateBatched(context.Background(), [][]int32{{1, 6, 7}}, text.SamplingConfig{Temperature: 0, TopP: 1}, 2, nil, nil, nil)
			require.NoError(t, err)
			require.NoError(t, mr.Close())
			assert.True(t, cancelled)
			assert.True(t, mr.closed)
			assert.Nil(t, mr.Gpuer)
			assert.Nil(t, mr.Reader)
			assert.Nil(t, mr.lmHeadPtr)
			assert.Nil(t, mr.tokenEmbdPtr)
			assert.Nil(t, mr.finalNormPtr)
			assert.Nil(t, mr.residentLayers)
			assert.Nil(t, mr.packedLayers)
			assert.Nil(t, mr.kvPool.buf, "the KV pool is freed")
			assert.Empty(t, mr.weightChunks.Buffers)
		})
		t.Run("closing twice is harmless", func(t *testing.T) {
			mr := loadMultiLayer(t, writeMultiLayerLlamaGGUF(t, 1), RunnerOptions{Platform: gpuer.PLATFORM_CPU})
			require.NoError(t, mr.Close())
			assert.NoError(t, mr.Close())
		})
		t.Run("an empty runner closes cleanly", func(t *testing.T) {
			assert.NoError(t, (&ModelRunner{}).Close())
		})
		t.Run("a closed runner refuses promotion", func(t *testing.T) {
			mr := loadMultiLayer(t, writeMultiLayerLlamaGGUF(t, 2), RunnerOptions{Platform: gpuer.PLATFORM_CPU})
			require.NoError(t, mr.Close())
			assert.ErrorIs(t, mr.PromoteLayer(context.Background()), ErrRunnerClosed)
		})
		t.Run("shared arena chunks are not freed, only released", func(t *testing.T) {
			arena := NewSharedWeightArena()
			mr, _ := boundedModel(t, 6, arena)
			require.NoError(t, mr.ClaimArena(context.Background()))
			require.Same(t, mr, arena.owner)
			size := arena.Size()
			require.NoError(t, mr.Close())
			assert.Nil(t, arena.owner)
			assert.Equal(t, size, arena.Size(), "the arena buffer outlives the runner")
		})
	})
}

func Test_kvQuantBlkBytes(t *testing.T) {
	assert.Equal(t, 36, kvQuantBlkBytes("q8_0"))
	assert.Equal(t, 24, kvQuantBlkBytes("q4_1"))
	assert.Equal(t, 0, kvQuantBlkBytes(""), "an fp32 pool has no block format")
	assert.Equal(t, 0, kvQuantBlkBytes("q4_0"), "the q4_0 spelling is canonicalised before it gets here")
}

// coreDriver reports a fixed number of cores.
type coreDriver struct {
	backend.GPUDriver
	cores int
}

func (d coreDriver) CoreCount() int { return d.cores }

func Test_boundedGroupCount(t *testing.T) {
	g, _ := newCPUCtx(t)
	driver := func(cores int) backend.GPUDriver { return coreDriver{GPUDriver: g.Driver, cores: cores} }

	t.Run("one group per core", func(t *testing.T) {
		assert.Equal(t, uint32(12), boundedGroupCount(driver(12)))
	})
	t.Run("a missing driver or core count assumes eight", func(t *testing.T) {
		assert.Equal(t, uint32(8), boundedGroupCount(nil))
		assert.Equal(t, uint32(8), boundedGroupCount(driver(0)))
		assert.Equal(t, uint32(8), boundedGroupCount(driver(-3)))
	})
	t.Run("never more than 64", func(t *testing.T) {
		assert.Equal(t, uint32(64), boundedGroupCount(driver(200)))
	})
}

func TestModelRunner_initPools(t *testing.T) {
	t.Run("names the pools and marks the KV pool zero-once", func(t *testing.T) {
		var mr ModelRunner
		mr.initPools(hostKVMemory{})
		assert.Equal(t, "KV", mr.kvPool.name)
		assert.True(t, mr.kvPool.zeroOnlyWhenFresh)
		assert.Equal(t, "KV (chunked)", mr.kvChunkPool.name)
		assert.Equal(t, "DeltaNet state", mr.deltaStatePool.name)
		assert.Equal(t, "DeltaNet conv history", mr.deltaHistPool.name)
		assert.False(t, mr.deltaStatePool.zeroOnlyWhenFresh, "recurrent state must start at zero for every generation")
	})
	t.Run("only the KV pools go where the option says", func(t *testing.T) {
		var mr ModelRunner
		mr.initPools(hostKVMemory{})
		assert.Equal(t, []kvMemory{hostKVMemory{}, hostKVMemory{}, deviceKVMemory{}, deviceKVMemory{}},
			[]kvMemory{mr.kvPool.mem, mr.kvChunkPool.mem, mr.deltaStatePool.mem, mr.deltaHistPool.mem})
	})
}
