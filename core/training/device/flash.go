package device

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/modelrunner/core/intconv"
	"github.com/siherrmann/modelrunner/core/training/ops"
)

// Fused attention (gpuer/platform/{rocm,cuda,metal}: training_flash*; every platform, see KERNEL_PARITY.md): implements ops.FlashDev. The operands are
// converted to fp16 once per call (q, k, v row-major or transposed per head, see the shader header), then one kernel per product family walks the
// keys (or the query rows) of every 16-row/16-key tile: no score matrix, no per-chunk launches. A platform without the capability
// (or a kernel blob without the kernels) uses the chunked batched-GEMM attention of ops/attention_gemm.go; SetFlash forces it off for A/B tests.

var _ ops.FlashDev = (*Session)(nil)

func (s *Session) flashAvailable() bool {
	if s.flashState == 0 {
		s.flashState = 2
		if s.fusedAvailable("flash_attention_fwd_h128_kernel") {
			s.flashState = 1
			s.flashBwd = s.hasKernel("flash_attention_bwd_dq_h128_kernel")
		}
	}
	return s.flashState == 1
}

// flashBucket is the kernel bucket of a head size: the kernels are named h64 / h128 / h256 / h512 and take the actual size as their last
// argument (0 when the size is above 512).
func flashBucket(hd int) int {
	for _, b := range []int{64, 128, 256, 512} {
		if hd <= b {
			return b
		}
	}
	return 0
}

// flashHeadOK reports whether the fused kernels run this head size here: any multiple of 8 up to 512 (of 16 in the h512 bucket, whose two
// halves split the columns), or exactly 64/128/256/512 for gfx12's WMMA kernels.
func (s *Session) flashHeadOK(hd int) bool {
	b := flashBucket(hd)
	if b == 0 || hd%8 != 0 || (b == 512 && hd%16 != 0) {
		return false
	}
	return !s.flashExactHeads() || hd == b
}

// FlashSupported reports whether the fused forward kernel exists for this head size.
func (s *Session) FlashSupported(hd int) bool { return s.flashAvailable() && s.flashHeadOK(hd) }

// FlashBwdSupported reports whether the fused backward kernels exist for this head size.
func (s *Session) FlashBwdSupported(hd int) bool {
	return s.FlashSupported(hd) && s.flashBwd
}

// SetFlash forces the fused attention on or off (tests, A/B); it reports whether it was available before.
func (s *Session) SetFlash(on bool) bool {
	had := s.flashAvailable()
	if had && !on {
		s.flashState = 2
	} else if on {
		s.flashState = 0
		_ = s.flashAvailable()
	}
	return had
}

// fscratch returns a persistent device scratch buffer of at least bytes, by name.
func (s *Session) fscratch(name string, bytes int64) (backend.DevicePtr, error) {
	if s.fs == nil {
		s.fs = map[string]*scratch{}
	}
	b := s.fs[name]
	if b == nil {
		b = &scratch{}
		s.fs[name] = b
	}
	if err := s.grow(b, max(bytes, 16)); err != nil {
		return nil, err
	}
	return b.ptr, nil
}

// flashOne is a device buffer holding the float 1 (the "no scaling" argument of the conversion kernels).
func (s *Session) flashOne() (backend.DevicePtr, error) {
	if s.one == nil {
		p, err := s.G.Driver.Alloc(16)
		if err != nil {
			return nil, err
		}
		one := []float32{1, 1, 1, 1}
		if err := s.h2d(p, f32bytes(one)); err != nil {
			return nil, err
		}
		s.one = p
	}
	return s.one, nil
}

// flashPrep converts a [T][heads*hd] fp32 tensor to fp16 (row-major, into name) or, with transposed, to [heads][hd][TP] (zero padded);
// mulp points at the scale factor to apply (flashOne for none).
func (s *Session) flashPrep(src backend.DevicePtr, name string, mulp backend.DevicePtr, T, TP, heads, hd int, transposed bool) (backend.DevicePtr, error) {
	if !transposed {
		n := int64(T) * int64(heads) * int64(hd)
		dst, err := s.fscratch(name, n*2)
		if err != nil {
			return nil, err
		}
		g := min((n+1023)/1024, 65535)
		return dst, s.G.Engine.DispatchKernel(s.ctx, "cast_f32_f16_device_scale_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1},
			[]backend.DevicePtr{src, dst, mulp}, []any{intconv.To[uint64](n)})
	}
	total := int64(heads) * int64(hd) * int64(TP)
	dst, err := s.fscratch(name, total*2)
	if err != nil {
		return nil, err
	}
	return dst, s.G.Engine.DispatchKernel(s.ctx, "flash_prep_t_kernel", [3]uint32{intconv.To[uint32](TP / 64), intconv.To[uint32]((heads*hd + 63) / 64), 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{src, dst, mulp}, []any{intconv.To[int32](T), intconv.To[int32](TP), intconv.To[int32](heads), intconv.To[int32](hd)})
}

// flashAux returns the device pointers of the optional segment and sink inputs (nil when absent) and their flags.
func (s *Session) flashAux(a ops.FlashArgs) (seg, sinks backend.DevicePtr, useSeg, hasSink int32, err error) {
	if a.Seg != nil {
		if seg, err = s.ptr(a.Seg); err != nil {
			return
		}
		useSeg = 1
	}
	if a.Sinks != nil {
		if sinks, err = s.ptr(a.Sinks); err != nil {
			return
		}
		hasSink = 1
	}
	return
}

// FlashFwd computes o and lse (the log-sum-exp over keys and the sink) of one attention call.
func (s *Session) FlashFwd(a ops.FlashArgs) error {
	if !s.flashHeadOK(a.HD) {
		return fmt.Errorf("gpu: no fused attention kernel for head size %d", a.HD)
	}
	bucket := flashBucket(a.HD)
	tp := (a.T + 63) &^ 63
	one, err := s.flashOne()
	if err != nil {
		return err
	}
	var qp, kp, vp, op, lp backend.DevicePtr
	if qp, err = s.ptr(a.Q); err != nil {
		return err
	}
	if kp, err = s.ptr(a.K); err != nil {
		return err
	}
	if vp, err = s.ptr(a.V); err != nil {
		return err
	}
	if op, err = s.ptr(a.O); err != nil {
		return err
	}
	if lp, err = s.ptr(a.LSE); err != nil {
		return err
	}
	qh, err := s.flashPrep(qp, "q", one, a.T, tp, a.NH, a.HD, false)
	if err != nil {
		return err
	}
	kh, err := s.flashPrep(kp, "k", one, a.T, tp, a.NKV, a.HD, false)
	if err != nil {
		return err
	}
	vt, err := s.flashPrep(vp, "vt", one, a.T, tp, a.NKV, a.HD, true)
	if err != nil {
		return err
	}
	seg, sinks, useSeg, hasSink, err := s.flashAux(a)
	if err != nil {
		return err
	}
	if seg == nil {
		seg = lp
	}
	if sinks == nil {
		sinks = lp
	}
	rb := 64
	if bucket == 512 {
		rb = 32
	}
	s.prof.Launches++
	err = s.G.Engine.DispatchKernel(s.ctx, fmt.Sprintf("flash_attention_fwd_h%d_kernel", bucket), [3]uint32{intconv.To[uint32]((a.T + rb - 1) / rb), intconv.To[uint32](a.NH), 1}, [3]uint32{128, 1, 1},
		[]backend.DevicePtr{qh, kh, vt, op, lp, seg, sinks},
		[]any{intconv.To[int32](a.T), intconv.To[int32](tp), intconv.To[int32](a.NH), intconv.To[int32](a.NKV), intconv.To[int32](a.Window), b32(a.Bidirectional), a.Scale, a.Softcap, useSeg, hasSink, intconv.To[int32](a.HD)})
	s.MarkWritten(a.O)
	s.MarkWritten(a.LSE)
	return err
}

func b32(b bool) int32 {
	if b {
		return 1
	}
	return 0
}

// FlashBwd computes dq, dk, dv of one attention call (a.O and a.LSE are the forward results).
func (s *Session) FlashBwd(a ops.FlashBwdArgs) error {
	if !s.flashHeadOK(a.HD) || !s.flashBwd {
		return fmt.Errorf("gpu: no fused attention backward kernel for head size %d", a.HD)
	}
	bucket := flashBucket(a.HD)
	T, nH, nKV, hd := a.T, a.NH, a.NKV, a.HD
	tp := (T + 63) &^ 63
	eng := s.G.Engine
	one, err := s.flashOne()
	if err != nil {
		return err
	}
	var qp, kp, vp, op, lp, dop, dqp, dkp, dvp backend.DevicePtr
	if qp, err = s.ptr(a.Q); err != nil {
		return err
	}
	if kp, err = s.ptr(a.K); err != nil {
		return err
	}
	if vp, err = s.ptr(a.V); err != nil {
		return err
	}
	if op, err = s.ptr(a.O); err != nil {
		return err
	}
	if lp, err = s.ptr(a.LSE); err != nil {
		return err
	}
	if dop, err = s.ptr(a.DO); err != nil {
		return err
	}
	if dqp, err = s.ptr(a.DQ); err != nil {
		return err
	}
	if dkp, err = s.ptr(a.DK); err != nil {
		return err
	}
	if dvp, err = s.ptr(a.DV); err != nil {
		return err
	}

	// the gradient scale: stats = [bits of max|dO|, dsc, 1/dsc, unused]
	stats := s.Zeros(4)
	defer stats.Free()
	sp, err := s.ptr(stats)
	if err != nil {
		return err
	}
	nDO := int64(T) * int64(nH) * int64(hd)
	g := min((nDO+1023)/1024, 4096)
	if err = eng.DispatchKernel(s.ctx, "flash_absmax_kernel", [3]uint32{uint32(max(g, 1)), 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{dop, sp}, []any{intconv.To[uint64](nDO)}); err != nil {
		return err
	}
	if err = eng.DispatchKernel(s.ctx, "flash_dsc_kernel", [3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, []backend.DevicePtr{sp}, nil); err != nil {
		return err
	}
	dscp := sp.Offset(4, 12)
	// D = rowsum(dO * O) per (row, head), then the row statistics transposed to [h][q]
	delta := s.Alloc(T * nH)
	defer delta.Free()
	dp, err := s.ptr(delta)
	if err != nil {
		return err
	}
	if err = eng.DispatchKernel(s.ctx, "attn_bwd_delta_kernel", [3]uint32{intconv.To[uint32](T * nH), 1, 1}, [3]uint32{128, 1, 1}, []backend.DevicePtr{dop, op, dp}, []any{intconv.To[int32](hd)}); err != nil {
		return err
	}
	lseT, err := s.fscratch("lseT", int64(nH)*int64(tp)*4)
	if err != nil {
		return err
	}
	dT, err := s.fscratch("dT", int64(nH)*int64(tp)*4)
	if err != nil {
		return err
	}
	rs := int64(nH) * int64(tp)
	if err = eng.DispatchKernel(s.ctx, "flash_rowstats_kernel", [3]uint32{intconv.To[uint32](min((rs+255)/256, 65535)), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{lp, dp, sp, lseT, dT}, []any{intconv.To[int32](T), intconv.To[int32](tp), intconv.To[int32](nH)}); err != nil {
		return err
	}
	// operand copies
	qh, err := s.flashPrep(qp, "q", one, T, tp, nH, hd, false)
	if err != nil {
		return err
	}
	kh, err := s.flashPrep(kp, "k", one, T, tp, nKV, hd, false)
	if err != nil {
		return err
	}
	vh, err := s.flashPrep(vp, "v", one, T, tp, nKV, hd, false)
	if err != nil {
		return err
	}
	doh, err := s.flashPrep(dop, "do", dscp, T, tp, nH, hd, false)
	if err != nil {
		return err
	}
	kt, err := s.flashPrep(kp, "kt", one, T, tp, nKV, hd, true)
	if err != nil {
		return err
	}
	qt, err := s.flashPrep(qp, "qt", one, T, tp, nH, hd, true)
	if err != nil {
		return err
	}
	dot, err := s.flashPrep(dop, "dot", dscp, T, tp, nH, hd, true)
	if err != nil {
		return err
	}
	seg, _, useSeg, _, err := s.flashAux(ops.FlashArgs{Seg: a.Seg})
	if err != nil {
		return err
	}
	segEnd := seg
	if a.SegEnd != nil {
		if segEnd, err = s.ptr(a.SegEnd); err != nil {
			return err
		}
	}
	if seg == nil {
		seg, segEnd = lp, lp
	}
	rb := 64
	if bucket == 512 {
		rb = 32
	}
	common := []any{intconv.To[int32](T), intconv.To[int32](tp), intconv.To[int32](nH), intconv.To[int32](nKV), intconv.To[int32](a.Window), b32(a.Bidirectional), a.Scale, a.Softcap, useSeg, intconv.To[int32](hd)}
	s.prof.Launches++
	if err = eng.DispatchKernel(s.ctx, fmt.Sprintf("flash_attention_bwd_dq_h%d_kernel", bucket), [3]uint32{intconv.To[uint32]((T + rb - 1) / rb), intconv.To[uint32](nH), 1}, [3]uint32{128, 1, 1},
		[]backend.DevicePtr{qh, kh, vh, doh, kt, lseT, dT, sp, dqp, seg}, common); err != nil {
		return err
	}
	dkvArgs := []backend.DevicePtr{qh, kh, vh, doh, qt, dot, lseT, dT, sp, dkp, dvp, seg, segEnd}
	launch := func(name string) error {
		s.prof.Launches++
		return eng.DispatchKernel(s.ctx, name, [3]uint32{intconv.To[uint32]((T + rb - 1) / rb), intconv.To[uint32](nKV), 1}, [3]uint32{128, 1, 1}, dkvArgs, common)
	}
	if bucket <= 128 {
		err = launch(fmt.Sprintf("flash_attention_bwd_dkv_h%d_kernel", bucket))
	} else if err = launch(fmt.Sprintf("flash_attention_bwd_dv_h%d_kernel", bucket)); err == nil {
		err = launch(fmt.Sprintf("flash_attention_bwd_dk_h%d_kernel", bucket))
	}
	s.MarkWritten(a.DQ)
	s.MarkWritten(a.DK)
	s.MarkWritten(a.DV)
	return err
}

// DeltaWide128 reports whether the two-threads-per-column delta-rule kernels exist (ops.DeltaWideDev). Capability and kernel presence decide.
func (s *Session) DeltaWide128() bool {
	if s.deltaWide == 0 {
		s.deltaWide = 2
		if s.wmmaOnlyAvailable("delta_rule_fwd_wave_d128_kernel") {
			s.deltaWide = 1
		}
	}
	return s.deltaWide == 1
}

// SetDeltaWide forces the wide delta-rule kernels on or off (tests, A/B).
func (s *Session) SetDeltaWide(on bool) {
	if on {
		s.deltaWide = 0
	} else {
		s.deltaWide = 2
	}
}

// HadamardWave reports whether the wave-per-segment Hadamard kernel exists (ops.HadamardWaveDev). Capability and kernel presence decide.
func (s *Session) HadamardWave() bool {
	if s.hadWave == 0 {
		s.hadWave = 2
		if s.wmmaOnlyAvailable("hadamard_train_wave_kernel") {
			s.hadWave = 1
		}
	}
	return s.hadWave == 1
}

// SetHadamardWave forces the wave Hadamard kernel on or off (tests, A/B).
func (s *Session) SetHadamardWave(on bool) {
	if on {
		s.hadWave = 0
	} else {
		s.hadWave = 2
	}
}
