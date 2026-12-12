package graphs

import "github.com/siherrmann/gpuer/backend"

// TODO: add comment
func LayerBase(residentLayers []backend.DevicePtr, layerLogicalOffsets []uint64, l int) uint64 {
	if l >= 0 && l < len(layerLogicalOffsets) {
		return layerLogicalOffsets[l]
	}
	if l >= 0 && l < len(residentLayers) && residentLayers[l] != nil && residentLayers[0] != nil {
		return uint64(residentLayers[l].RawPointer() - residentLayers[0].RawPointer())
	}
	return 0
}
