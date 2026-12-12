package tokenmask

// Pick chooses among the legal tokens the one with the highest score; scores[i]
// is the logit of allowed[i].
func Pick(allowed []int32, scores []float32) (int32, bool) {
	if len(allowed) == 0 || len(allowed) != len(scores) {
		return 0, false
	}
	best, bestScore := allowed[0], scores[0]
	for i := 1; i < len(allowed); i++ {
		if scores[i] > bestScore {
			best, bestScore = allowed[i], scores[i]
		}
	}
	return best, true
}

// TODO: add comment
func PickFromCandidates(allowed []int32, candIdx []int32, candVals []float32) (int32, bool) {
	if len(allowed) == 0 {
		return 0, false
	}
	if len(allowed) == 1 {
		return allowed[0], true
	}

	limit := len(candIdx)
	if len(candVals) < limit {
		limit = len(candVals)
	}

	for i := 0; i < limit; i++ {
		if candIdx[i] < 0 {
			continue
		}
		if contains(allowed, candIdx[i]) {
			return candIdx[i], true
		}
	}
	return allowed[0], false
}

// TODO: add comment
func contains(allowed []int32, token int32) bool {
	low, high := 0, len(allowed)-1
	for low <= high {
		mid := int(uint(low+high) >> 1)
		switch {
		case allowed[mid] == token:
			return true
		case allowed[mid] < token:
			low = mid + 1
		default:
			high = mid - 1
		}
	}
	return false
}
