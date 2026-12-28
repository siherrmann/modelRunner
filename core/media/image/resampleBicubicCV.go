package image

import "math"

// cvFilter is the share of four neighbours in one resized pixel.
type cvFilter struct {
	at [4]int
	w  [4]float32
}

// cvFilters are the filters of one axis: the cubic of OpenCV (a = -0.75) at its original width, also when the image shrinks.
func cvFilters(in, out int) []cvFilter {
	const a = float32(-0.75)
	filters := make([]cvFilter, out)
	for i := range filters {
		pos := float32((float64(i)+0.5)*float64(in)/float64(out) - 0.5)
		base := int(math.Floor(float64(pos)))
		x := pos - float32(base)
		y := 1 - x
		f := &filters[i]
		for j := range f.at {
			f.at[j] = min(max(base+j-1, 0), in-1)
		}
		f.w[0], f.w[1], f.w[2] = a*x*y*y, ((a+2)*x-(a+3))*x*x+1, ((a+2)*y-(a+3))*y*y+1
		f.w[3] = 1 - f.w[0] - f.w[1] - f.w[2]
	}
	return filters
}

// ResizeBicubicCV resizes like cv2.resize(INTER_CUBIC) does with float pixels: no antialiasing, and values beyond the range of the image stay.
func ResizeBicubicCV(img *ImageTensor, height, width int) *ImageTensor {
	if img.Height == height && img.Width == width {
		return img
	}
	cols, rows, out := cvFilters(img.Width, width), cvFilters(img.Height, height), NewImageTensor(img.Channels, height, width)
	for c := range img.Channels {
		plane := img.Data[c*img.Height*img.Width:]
		to := out.Data[c*height*width:]
		for y, row := range rows {
			for x, col := range cols {
				var sum float32
				for j, atY := range row.at {
					line := plane[atY*img.Width:]
					sum += row.w[j] * (col.w[0]*line[col.at[0]] + col.w[1]*line[col.at[1]] + col.w[2]*line[col.at[2]] + col.w[3]*line[col.at[3]])
				}
				to[y*width+x] = sum
			}
		}
	}
	return out
}
