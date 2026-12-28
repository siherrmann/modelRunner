package image

import (
	"errors"

	"github.com/siherrmann/modelrunner/core/intconv"
)

// This file is a bit-exact port of the libjpeg / libjpeg-turbo decode path that
// Pillow (and so the HuggingFace image processors) use: Huffman decoding of
// baseline and progressive 8-bit JPEGs, the integer islow inverse DCT
// (jidctint.c), fancy triangle chroma upsampling (jdsample.c) and the
// table-based YCbCr->RGB conversion (jdcolor.c). The Go standard library decoder
// differs in all three of the latter (different IDCT rounding, no fancy
// upsampling, different colour-conversion rounding), which moves pixels by up to
// 4 levels and thereby the embeddings computed from them. Unsupported streams
// (arithmetic coding, 12-bit, CMYK/YCCK, 16-bit tables, odd sampling ratios)
// are reported as errors; callers must not fall back to another decoder.

var errJPEGUnsupported = errors.New("jpegExact: unsupported JPEG")

var jpegZigzag = [64]int{
	0, 1, 8, 16, 9, 2, 3, 10,
	17, 24, 32, 25, 18, 11, 4, 5,
	12, 19, 26, 33, 40, 48, 41, 34,
	27, 20, 13, 6, 7, 14, 21, 28,
	35, 42, 49, 56, 57, 50, 43, 36,
	29, 22, 15, 23, 30, 37, 44, 51,
	58, 59, 52, 45, 38, 31, 39, 46,
	53, 60, 61, 54, 47, 55, 62, 63,
}

type jpegHuff struct {
	maxcode [18]int32 // largest code of each length, -1 if none
	valptr  [17]int32
	mincode [17]int32
	vals    []byte
}

func newJPEGHuff(counts [16]byte, vals []byte) *jpegHuff {
	h := &jpegHuff{vals: vals}
	code := int32(0)
	k := int32(0)
	for l := 1; l <= 16; l++ {
		n := int32(counts[l-1])
		if n == 0 {
			h.maxcode[l] = -1
		} else {
			h.valptr[l] = k
			h.mincode[l] = code
			code += n
			k += n
			h.maxcode[l] = code - 1
		}
		code <<= 1
	}
	h.maxcode[17] = 0x7fffffff
	return h
}

type jpegComp struct {
	id         byte
	h, v       int
	tq         int
	dc, ac     int
	pred       int
	blocksW    int // allocated blocks per row (padded to whole MCUs)
	blocksH    int
	bpl, bpc   int // blocks per line / column covered by a non-interleaved scan
	downW      int // downsampled width / height in samples
	downH      int
	coefs      []int16
	quant      [64]int32 // natural order, latched at the first scan of the component
	quantReady bool
	plane      []byte // after IDCT: blocksW*8 x blocksH*8
}

type jpegDecoder struct {
	data []byte
	pos  int

	width, height int
	comps         []*jpegComp
	hmax, vmax    int
	progressive   bool
	quant         [4][64]int32
	dcT, acT      [4]*jpegHuff
	restart       int
	mcusX, mcusY  int
	adobe         bool
	adobeXform    int
	sawFrame      bool

	// bit reader
	bitBuf    uint32
	bitCnt    int
	hitMarker bool
	eobrun    int
}

// decodeJPEGExact decodes data to interleaved 8-bit RGB exactly as libjpeg would
// (islow IDCT, fancy upsampling). It returns an error for malformed streams and
// for features this decoder does not implement (there is no fallback decoder).
func decodeJPEGExact(data []byte) (rgb []byte, w, h int, err error) {
	d := &jpegDecoder{data: data}
	if err := d.parse(); err != nil {
		return nil, 0, 0, err
	}
	rgb, ok := d.output()
	if !ok {
		return nil, 0, 0, errJPEGUnsupported
	}
	return rgb, d.width, d.height, nil
}

func (d *jpegDecoder) u16() (int, error) {
	if d.pos+2 > len(d.data) {
		return 0, errors.New("jpegExact: truncated")
	}
	v := int(d.data[d.pos])<<8 | int(d.data[d.pos+1])
	d.pos += 2
	return v, nil
}

func (d *jpegDecoder) parse() error {
	if len(d.data) < 4 || d.data[0] != 0xFF || d.data[1] != 0xD8 {
		return errors.New("jpegExact: not a JPEG")
	}
	d.pos = 2
	for {
		for d.pos < len(d.data) && d.data[d.pos] != 0xFF {
			d.pos++
		}
		for d.pos < len(d.data) && d.data[d.pos] == 0xFF {
			d.pos++
		}
		if d.pos >= len(d.data) {
			return errors.New("jpegExact: no EOI")
		}
		m := d.data[d.pos]
		d.pos++
		if m == 0xD9 {
			if !d.sawFrame {
				return errors.New("jpegExact: no frame")
			}
			return nil
		}
		if m == 0x00 || m == 0x01 || (m >= 0xD0 && m <= 0xD8) {
			continue
		}
		n, err := d.u16()
		if err != nil || n < 2 || d.pos+n-2 > len(d.data) {
			return errors.New("jpegExact: bad segment")
		}
		seg := d.data[d.pos : d.pos+n-2]
		end := d.pos + n - 2
		switch {
		case m == 0xC0 || m == 0xC1 || m == 0xC2:
			d.progressive = m == 0xC2
			if err := d.parseSOF(seg); err != nil {
				return err
			}
		case m == 0xC3 || (m >= 0xC5 && m <= 0xCF && m != 0xC8 && m != 0xCC && m != 0xC4):
			return errJPEGUnsupported
		case m == 0xC4:
			if err := d.parseDHT(seg); err != nil {
				return err
			}
		case m == 0xDB:
			if err := d.parseDQT(seg); err != nil {
				return err
			}
		case m == 0xDD:
			if len(seg) < 2 {
				return errors.New("jpegExact: bad DRI")
			}
			d.restart = int(seg[0])<<8 | int(seg[1])
		case m == 0xEE:
			if len(seg) >= 12 && string(seg[:5]) == "Adobe" {
				d.adobe = true
				d.adobeXform = int(seg[11])
			}
		case m == 0xDA:
			d.pos = end
			if err := d.parseSOS(seg); err != nil {
				return err
			}
			continue
		}
		d.pos = end
	}
}

func (d *jpegDecoder) parseSOF(seg []byte) error {
	if d.sawFrame || len(seg) < 6 || seg[0] != 8 {
		return errJPEGUnsupported
	}
	d.height = int(seg[1])<<8 | int(seg[2])
	d.width = int(seg[3])<<8 | int(seg[4])
	nc := int(seg[5])
	if d.width == 0 || d.height == 0 || (nc != 1 && nc != 3) || len(seg) < 6+3*nc {
		return errJPEGUnsupported
	}
	for i := 0; i < nc; i++ {
		c := &jpegComp{id: seg[6+3*i], h: int(seg[7+3*i] >> 4), v: int(seg[7+3*i] & 15), tq: int(seg[8+3*i])}
		if c.h < 1 || c.h > 4 || c.v < 1 || c.v > 4 || c.tq > 3 {
			return errJPEGUnsupported
		}
		d.comps = append(d.comps, c)
		d.hmax, d.vmax = max(d.hmax, c.h), max(d.vmax, c.v)
	}
	if nc == 1 {
		d.comps[0].h, d.comps[0].v = 1, 1
		d.hmax, d.vmax = 1, 1
	}
	d.mcusX = (d.width + 8*d.hmax - 1) / (8 * d.hmax)
	d.mcusY = (d.height + 8*d.vmax - 1) / (8 * d.vmax)
	for _, c := range d.comps {
		c.blocksW, c.blocksH = d.mcusX*c.h, d.mcusY*c.v
		c.downW = (d.width*c.h + d.hmax - 1) / d.hmax
		c.downH = (d.height*c.v + d.vmax - 1) / d.vmax
		c.bpl, c.bpc = (c.downW+7)/8, (c.downH+7)/8
		c.coefs = make([]int16, c.blocksW*c.blocksH*64)
	}
	d.sawFrame = true
	return nil
}

func (d *jpegDecoder) parseDHT(seg []byte) error {
	for len(seg) > 0 {
		if len(seg) < 17 {
			return errors.New("jpegExact: bad DHT")
		}
		tc, th := seg[0]>>4, seg[0]&15
		var counts [16]byte
		total := 0
		for i := 0; i < 16; i++ {
			counts[i] = seg[1+i]
			total += int(counts[i])
		}
		if tc > 1 || th > 3 || total > 256 || len(seg) < 17+total {
			return errors.New("jpegExact: bad DHT")
		}
		t := newJPEGHuff(counts, append([]byte(nil), seg[17:17+total]...))
		if tc == 0 {
			d.dcT[th] = t
		} else {
			d.acT[th] = t
		}
		seg = seg[17+total:]
	}
	return nil
}

func (d *jpegDecoder) parseDQT(seg []byte) error {
	for len(seg) > 0 {
		pq, tq := seg[0]>>4, seg[0]&15
		if tq > 3 || pq > 1 {
			return errJPEGUnsupported
		}
		size := 64 * (int(pq) + 1)
		if len(seg) < 1+size {
			return errors.New("jpegExact: bad DQT")
		}
		for i := 0; i < 64; i++ {
			var v int32
			if pq == 0 {
				v = int32(seg[1+i])
			} else {
				v = int32(seg[1+2*i])<<8 | int32(seg[2+2*i])
			}
			d.quant[tq][jpegZigzag[i]] = v
		}
		seg = seg[1+size:]
	}
	return nil
}

// ---- bit reader ----

func (d *jpegDecoder) fill() {
	for d.bitCnt <= 24 {
		var b byte
		if !d.hitMarker && d.pos < len(d.data) {
			b = d.data[d.pos]
			if b == 0xFF {
				if d.pos+1 < len(d.data) && d.data[d.pos+1] == 0x00 {
					d.pos += 2
				} else {
					d.hitMarker = true // leave the marker in place, feed zeros
					b = 0
				}
			} else {
				d.pos++
			}
		}
		d.bitBuf |= uint32(b) << uint(24-d.bitCnt)
		d.bitCnt += 8
	}
}

func (d *jpegDecoder) getBits(n int) int {
	if n == 0 {
		return 0
	}
	if d.bitCnt < n {
		d.fill()
	}
	v := int(d.bitBuf >> uint(32-n))
	d.bitBuf <<= uint(n)
	d.bitCnt -= n
	return v
}

func (d *jpegDecoder) getBit() int { return d.getBits(1) }

func (d *jpegDecoder) decodeHuff(h *jpegHuff) int {
	code := int32(0)
	for l := 1; l <= 16; l++ {
		code = code<<1 | intconv.Wrap[int32](d.getBit())
		if h.maxcode[l] >= 0 && code <= h.maxcode[l] && code >= h.mincode[l] {
			return int(h.vals[h.valptr[l]+code-h.mincode[l]])
		}
	}
	return 0
}

func extend(v, s int) int {
	if s == 0 {
		return 0
	}
	if v < 1<<uint(s-1) {
		return v - (1 << uint(s)) + 1
	}
	return v
}

func (d *jpegDecoder) resetBits() {
	d.bitBuf, d.bitCnt, d.hitMarker = 0, 0, false
}

func (d *jpegDecoder) handleRestart() {
	d.resetBits()
	for d.pos+1 < len(d.data) {
		if d.data[d.pos] == 0xFF && d.data[d.pos+1] >= 0xD0 && d.data[d.pos+1] <= 0xD7 {
			d.pos += 2
			break
		}
		if d.data[d.pos] == 0xFF && d.data[d.pos+1] != 0x00 && d.data[d.pos+1] != 0xFF {
			break // some other marker: do not run past it
		}
		d.pos++
	}
	for _, c := range d.comps {
		c.pred = 0
	}
	d.eobrun = 0
}

// ---- scans ----

func (d *jpegDecoder) parseSOS(seg []byte) error {
	if !d.sawFrame || len(seg) < 1 {
		return errors.New("jpegExact: SOS before SOF")
	}
	ns := int(seg[0])
	if ns < 1 || ns > len(d.comps) || len(seg) < 1+2*ns+3 {
		return errors.New("jpegExact: bad SOS")
	}
	var scan []*jpegComp
	for i := 0; i < ns; i++ {
		id, tbl := seg[1+2*i], seg[2+2*i]
		var c *jpegComp
		for _, cc := range d.comps {
			if cc.id == id {
				c = cc
			}
		}
		if c == nil {
			return errors.New("jpegExact: unknown scan component")
		}
		c.dc, c.ac = int(tbl>>4), int(tbl&15)
		if c.dc > 3 || c.ac > 3 {
			return errJPEGUnsupported
		}
		if !c.quantReady {
			c.quant = d.quant[c.tq]
			c.quantReady = true
		}
		scan = append(scan, c)
	}
	ss, se := int(seg[1+2*ns]), int(seg[2+2*ns])
	ah, al := int(seg[3+2*ns]>>4), int(seg[3+2*ns]&15)
	if !d.progressive {
		ss, se, ah, al = 0, 63, 0, 0
	}
	if ss > se || se > 63 {
		return errors.New("jpegExact: bad spectral selection")
	}
	d.resetBits()
	d.eobrun = 0
	for _, c := range d.comps {
		c.pred = 0
	}

	count := 0
	step := func() {
		if d.restart > 0 && count > 0 && count%d.restart == 0 {
			d.handleRestart()
		}
		count++
	}
	if ns == 1 {
		c := scan[0]
		for n := 0; n < c.bpl*c.bpc; n++ {
			step()
			bx, by := n%c.bpl, n/c.bpl
			off := (by*c.blocksW + bx) * 64
			if err := d.decodeBlock(c, c.coefs[off:off+64], ss, se, ah, al); err != nil {
				return err
			}
		}
	} else {
		for n := 0; n < d.mcusX*d.mcusY; n++ {
			step()
			mx, my := n%d.mcusX, n/d.mcusX
			for _, c := range scan {
				for v := 0; v < c.v; v++ {
					for h := 0; h < c.h; h++ {
						off := ((my*c.v+v)*c.blocksW + mx*c.h + h) * 64
						if err := d.decodeBlock(c, c.coefs[off:off+64], ss, se, ah, al); err != nil {
							return err
						}
					}
				}
			}
		}
	}
	// resync on the next marker after the entropy-coded segment
	d.resetBits()
	for d.pos+1 < len(d.data) {
		nx := d.data[d.pos+1]
		if d.data[d.pos] == 0xFF && nx != 0x00 && nx != 0xFF && !(nx >= 0xD0 && nx <= 0xD7) {
			break
		}
		d.pos++
	}
	return nil
}

func (d *jpegDecoder) decodeBlock(c *jpegComp, blk []int16, ss, se, ah, al int) error {
	if !d.progressive {
		dcT, acT := d.dcT[c.dc], d.acT[c.ac]
		if dcT == nil || acT == nil {
			return errors.New("jpegExact: missing Huffman table")
		}
		s := d.decodeHuff(dcT)
		c.pred += extend(d.getBits(s), s)
		blk[0] = intconv.Wrap[int16](c.pred)
		for k := 1; k < 64; k++ {
			rs := d.decodeHuff(acT)
			r, s := rs>>4, rs&15
			if s == 0 {
				if r != 15 {
					break
				}
				k += 15
				continue
			}
			k += r
			if k > 63 {
				break
			}
			blk[jpegZigzag[k]] = intconv.Wrap[int16](extend(d.getBits(s), s))
		}
		return nil
	}

	if ss == 0 { // DC scan
		if ah == 0 {
			dcT := d.dcT[c.dc]
			if dcT == nil {
				return errors.New("jpegExact: missing Huffman table")
			}
			s := d.decodeHuff(dcT)
			c.pred += extend(d.getBits(s), s)
			blk[0] = intconv.Wrap[int16](c.pred << uint(al))
		} else if d.getBit() != 0 {
			blk[0] |= int16(1 << uint(al))
		}
		return nil
	}

	acT := d.acT[c.ac]
	if acT == nil {
		return errors.New("jpegExact: missing Huffman table")
	}
	if ah == 0 { // AC first pass
		if d.eobrun > 0 {
			d.eobrun--
			return nil
		}
		for k := ss; k <= se; k++ {
			rs := d.decodeHuff(acT)
			r, s := rs>>4, rs&15
			if s != 0 {
				k += r
				if k > 63 {
					break
				}
				blk[jpegZigzag[k]] = intconv.Wrap[int16](extend(d.getBits(s), s) * (1 << uint(al)))
			} else if r == 15 {
				k += 15
			} else {
				d.eobrun = 1 << uint(r)
				if r > 0 {
					d.eobrun += d.getBits(r)
				}
				d.eobrun--
				break
			}
		}
		return nil
	}

	// AC refinement pass (jdphuff.c decode_mcu_AC_refine)
	p1, m1 := int16(1)<<uint(al), int16(-1)<<uint(al)
	adjust := func(pos int) {
		if d.getBit() != 0 && blk[pos]&p1 == 0 {
			if blk[pos] >= 0 {
				blk[pos] += p1
			} else {
				blk[pos] += m1
			}
		}
	}
	k := ss
	if d.eobrun == 0 {
		for ; k <= se; k++ {
			rs := d.decodeHuff(acT)
			r, s := rs>>4, rs&15
			var nv int16
			if s != 0 {
				if d.getBit() != 0 {
					nv = p1
				} else {
					nv = m1
				}
			} else if r != 15 {
				d.eobrun = 1 << uint(r)
				if r > 0 {
					d.eobrun += d.getBits(r)
				}
				break
			}
			for k <= se {
				pos := jpegZigzag[k]
				if blk[pos] != 0 {
					adjust(pos)
				} else {
					r--
					if r < 0 {
						break
					}
				}
				k++
			}
			if nv != 0 && k <= 63 {
				blk[jpegZigzag[k]] = nv
			}
		}
	}
	if d.eobrun > 0 {
		for ; k <= se; k++ {
			if pos := jpegZigzag[k]; blk[pos] != 0 {
				adjust(pos)
			}
		}
		d.eobrun--
	}
	return nil
}

// ---- IDCT (jidctint.c, jidct_islow) ----

const (
	jConstBits = 13
	jPass1Bits = 2

	fix0_298631336 = 2446
	fix0_390180644 = 3196
	fix0_541196100 = 4433
	fix0_765366865 = 6270
	fix0_899976223 = 7373
	fix1_175875602 = 9633
	fix1_501321110 = 12299
	fix1_847759065 = 15137
	fix1_961570560 = 16069
	fix2_053119869 = 16819
	fix2_562915447 = 20995
	fix3_072711026 = 25172
)

func descale(x int64, n uint) int64 { return (x + (1 << (n - 1))) >> n }

// idctRangeLimit is the libjpeg post-IDCT range_limit[x & RANGE_MASK] lookup
// (level shift by 128 and clamp, including the table wrap-around for values far
// out of range).
func idctRangeLimit(v int64) byte {
	m := v & 1023
	switch {
	case m < 128:
		return byte(m + 128)
	case m < 512:
		return 255
	case m < 896:
		return 0
	default:
		return byte(m - 896)
	}
}

// idct1D runs one pass of the islow butterfly on 8 inputs and returns the 8
// outputs before descaling: even part in (e0..e3 combined) and odd part.
func idct1D(in [8]int64) (o [8]int64) {
	z2, z3 := in[2], in[6]
	z1 := (z2 + z3) * fix0_541196100
	tmp2 := z1 + z3*(-fix1_847759065)
	tmp3 := z1 + z2*fix0_765366865
	tmp0 := (in[0] + in[4]) << jConstBits
	tmp1 := (in[0] - in[4]) << jConstBits
	tmp10, tmp13 := tmp0+tmp3, tmp0-tmp3
	tmp11, tmp12 := tmp1+tmp2, tmp1-tmp2

	tmp0, tmp1, tmp2, tmp3 = in[7], in[5], in[3], in[1]
	z1, z2, z3 = tmp0+tmp3, tmp1+tmp2, tmp0+tmp2
	z4 := tmp1 + tmp3
	z5 := (z3 + z4) * fix1_175875602
	tmp0 *= fix0_298631336
	tmp1 *= fix2_053119869
	tmp2 *= fix3_072711026
	tmp3 *= fix1_501321110
	z1 *= -fix0_899976223
	z2 *= -fix2_562915447
	z3 *= -fix1_961570560
	z4 *= -fix0_390180644
	z3 += z5
	z4 += z5
	tmp0 += z1 + z3
	tmp1 += z2 + z4
	tmp2 += z2 + z3
	tmp3 += z1 + z4

	o[0], o[7] = tmp10+tmp3, tmp10-tmp3
	o[1], o[6] = tmp11+tmp2, tmp11-tmp2
	o[2], o[5] = tmp12+tmp1, tmp12-tmp1
	o[3], o[4] = tmp13+tmp0, tmp13-tmp0
	return o
}

func idctIslow(coef []int16, q *[64]int32, out []byte, stride int) {
	var ws [64]int64
	for col := 0; col < 8; col++ {
		var in [8]int64
		for row := 0; row < 8; row++ {
			in[row] = int64(coef[row*8+col]) * int64(q[row*8+col])
		}
		o := idct1D(in)
		for row := 0; row < 8; row++ {
			ws[row*8+col] = descale(o[row], jConstBits-jPass1Bits)
		}
	}
	for row := 0; row < 8; row++ {
		var in [8]int64
		copy(in[:], ws[row*8:row*8+8])
		o := idct1D(in)
		dst := out[row*stride : row*stride+8]
		for i := 0; i < 8; i++ {
			dst[i] = idctRangeLimit(descale(o[i], jConstBits+jPass1Bits+3))
		}
	}
}

// ---- upsampling (jdsample.c) ----

// upsampleComp expands a component plane to full resolution (hs x vs times
// larger): libjpeg fancy triangle filters for 2x1, 2x2 and 1x2, sample
// replication otherwise. The result has downH*vs rows of downW*hs samples.
func upsampleComp(c *jpegComp, hs, vs int) (out []byte, stride int) {
	stride = c.downW * hs
	out = make([]byte, stride*c.downH*vs)
	in := func(row int) []byte {
		if row < 0 {
			row = 0
		}
		if row >= c.downH {
			row = c.downH - 1
		}
		return c.plane[row*c.blocksW*8 : row*c.blocksW*8+c.downW]
	}
	w := c.downW
	switch {
	case hs == 1 && vs == 1:
		for r := 0; r < c.downH; r++ {
			copy(out[r*stride:], in(r))
		}
	case hs == 2 && vs == 1 && w > 2:
		for r := 0; r < c.downH; r++ {
			src, dst := in(r), out[r*stride:(r+1)*stride]
			dst[0] = src[0]
			dst[1] = intconv.Wrap[byte]((int(src[0])*3 + int(src[1]) + 2) >> 2)
			for x := 1; x < w-1; x++ {
				v := int(src[x]) * 3
				dst[2*x] = intconv.Wrap[byte]((v + int(src[x-1]) + 1) >> 2)
				dst[2*x+1] = intconv.Wrap[byte]((v + int(src[x+1]) + 2) >> 2)
			}
			dst[2*w-2] = intconv.Wrap[byte]((int(src[w-1])*3 + int(src[w-2]) + 1) >> 2)
			dst[2*w-1] = src[w-1]
		}
	case hs == 2 && vs == 2 && w > 2:
		for r := 0; r < c.downH; r++ {
			for v := 0; v < 2; v++ {
				s0 := in(r)
				var s1 []byte
				if v == 0 {
					s1 = in(r - 1)
				} else {
					s1 = in(r + 1)
				}
				dst := out[(2*r+v)*stride : (2*r+v+1)*stride]
				cs := func(x int) int { return int(s0[x])*3 + int(s1[x]) }
				this, next := cs(0), cs(1)
				dst[0] = intconv.Wrap[byte]((this*4 + 8) >> 4)
				dst[1] = intconv.Wrap[byte]((this*3 + next + 7) >> 4)
				last := this
				this = next
				for x := 1; x < w-1; x++ {
					next = cs(x + 1)
					dst[2*x] = intconv.Wrap[byte]((this*3 + last + 8) >> 4)
					dst[2*x+1] = intconv.Wrap[byte]((this*3 + next + 7) >> 4)
					last = this
					this = next
				}
				dst[2*w-2] = intconv.Wrap[byte]((this*3 + last + 8) >> 4)
				dst[2*w-1] = intconv.Wrap[byte]((this*4 + 7) >> 4)
			}
		}
	case hs == 1 && vs == 2:
		for r := 0; r < c.downH; r++ {
			for v := 0; v < 2; v++ {
				s0 := in(r)
				var s1 []byte
				bias := 1
				if v == 0 {
					s1 = in(r - 1)
				} else {
					s1, bias = in(r+1), 2
				}
				dst := out[(2*r+v)*stride : (2*r+v+1)*stride]
				for x := 0; x < w; x++ {
					dst[x] = intconv.Wrap[byte]((int(s0[x])*3 + int(s1[x]) + bias) >> 2)
				}
			}
		}
	default: // integral replication
		for r := 0; r < c.downH; r++ {
			src := in(r)
			for v := 0; v < vs; v++ {
				dst := out[(r*vs+v)*stride : (r*vs+v+1)*stride]
				for x := 0; x < w; x++ {
					for h := 0; h < hs; h++ {
						dst[x*hs+h] = src[x]
					}
				}
			}
		}
	}
	return out, stride
}

// ---- colour conversion (jdcolor.c) ----

var (
	jCrR, jCbB, jCrG, jCbG [256]int32
)

func init() {
	const (
		half    = 1 << 15
		fixCrR  = 91881  // FIX(1.40200)
		fixCbB  = 116130 // FIX(1.77200)
		fixCrG  = 46802  // FIX(0.71414)
		fixCbG  = 22554  // FIX(0.34414)
		scaleBt = 16
	)
	for i := 0; i < 256; i++ {
		x := int32(i - 128)
		jCrR[i] = (fixCrR*x + half) >> scaleBt
		jCbB[i] = (fixCbB*x + half) >> scaleBt
		jCrG[i] = -fixCrG * x
		jCbG[i] = -fixCbG*x + half
	}
}

func clamp8(v int32) byte {
	if v < 0 {
		return 0
	}
	if v > 255 {
		return 255
	}
	return byte(v)
}

// output runs the IDCT on every block, upsamples chroma and converts to RGB.
func (d *jpegDecoder) output() ([]byte, bool) {
	for _, c := range d.comps {
		if d.hmax%c.h != 0 || d.vmax%c.v != 0 || !c.quantReady {
			return nil, false
		}
		stride := c.blocksW * 8
		c.plane = make([]byte, stride*c.blocksH*8)
		for by := 0; by < c.blocksH; by++ {
			for bx := 0; bx < c.blocksW; bx++ {
				off := (by*c.blocksW + bx) * 64
				idctIslow(c.coefs[off:off+64], &c.quant, c.plane[by*8*stride+bx*8:], stride)
			}
		}
	}
	w, h := d.width, d.height
	planes := make([][]byte, len(d.comps))
	strides := make([]int, len(d.comps))
	for i, c := range d.comps {
		planes[i], strides[i] = upsampleComp(c, d.hmax/c.h, d.vmax/c.v)
	}
	rgb := make([]byte, w*h*3)
	if len(d.comps) == 1 {
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				v := planes[0][y*strides[0]+x]
				o := (y*w + x) * 3
				rgb[o], rgb[o+1], rgb[o+2] = v, v, v
			}
		}
		return rgb, true
	}
	isRGB := false
	if d.adobe {
		isRGB = d.adobeXform == 0
	} else if d.comps[0].id == 'R' && d.comps[1].id == 'G' && d.comps[2].id == 'B' {
		isRGB = true
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			a := planes[0][y*strides[0]+x]
			b := planes[1][y*strides[1]+x]
			c := planes[2][y*strides[2]+x]
			o := (y*w + x) * 3
			if isRGB {
				rgb[o], rgb[o+1], rgb[o+2] = a, b, c
				continue
			}
			yy := int32(a)
			rgb[o] = clamp8(yy + jCrR[c])
			rgb[o+1] = clamp8(yy + ((jCbG[b] + jCrG[c]) >> 16))
			rgb[o+2] = clamp8(yy + jCbB[b])
		}
	}
	return rgb, true
}
