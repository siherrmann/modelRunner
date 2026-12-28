package pytorch

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"fmt"
	"io"

	"github.com/siherrmann/gpuer/core/intconv"
)

// This file implements just enough of Python's pickle protocol to parse the
// data.pkl a plain `torch.save(state_dict, path)` produces -- NOT a general
// pickle interpreter. torch.save's own object graph for a state_dict (a
// dict/OrderedDict of tensor name -> tensor) uses a small, stable opcode
// set that has been unchanged across torch versions for years; this parser
// recognizes exactly that set and errors loudly on anything else, rather
// than silently misinterpreting an object graph shape it wasn't built for.
// Verified against python3 -m pickletools's disassembly of a real
// torch.save output (protocol 2) -- see ptTensor's own doc comment for the
// object graph this produces.

// pyMark is pickle's MARK opcode's stack sentinel.
type pyMark struct{}

// pyGlobal is a pickle GLOBAL/STACK_GLOBAL reference (module, name) -- we
// never actually import/call these, only recognize the handful torch.save
// uses as tags (see applyReduce and resolvePersistentID).
type pyGlobal struct {
	Module string
	Name   string
}

// ptStorageRef identifies one tensor's underlying flat storage blob within
// the .bin archive's data/ directory, resolved from a BINPERSID's
// ('storage', dtype, key, location, numel) tuple.
type ptStorageRef struct {
	DType    string // torch storage class name with "Storage" stripped, e.g. "Float", "Half", "Long"
	Key      string // archive-relative storage file name under data/
	NumElems int64
}

// ptTensor is one fully-resolved state_dict entry, reconstructed from a
// torch._utils._rebuild_tensor[_v2] REDUCE call: (storage, storage_offset,
// size, stride, requires_grad, backward_hooks[, metadata]). Name is filled
// in by the caller from the dict key this value was stored under (pickle
// itself never associates a REDUCE result with its future dict key until
// SETITEMS runs).
type ptTensor struct {
	Name          string
	Storage       ptStorageRef
	StorageOffset int64
	Shape         []int64
	Stride        []int64
}

// TODO: add comment
func parsePyTorchStateDict(data []byte) (map[string]*ptTensor, error) {
	r := bufio.NewReader(bytes.NewReader(data))
	var stack []any
	memo := map[int]any{}

	readByte := func() (byte, error) { return r.ReadByte() }
	readN := func(n int) ([]byte, error) {
		if n > len(data) { // a damaged length must not reserve memory
			return nil, io.ErrUnexpectedEOF
		}
		buf := make([]byte, n)
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, err
		}
		return buf, nil
	}
	readUint16LE := func() (uint16, error) {
		b, err := readN(2)
		if err != nil {
			return 0, err
		}
		return binary.LittleEndian.Uint16(b), nil
	}
	readUint32LE := func() (uint32, error) {
		b, err := readN(4)
		if err != nil {
			return 0, err
		}
		return binary.LittleEndian.Uint32(b), nil
	}
	readInt32LE := func() (int32, error) {
		v, err := readUint32LE()
		return intconv.Wrap[int32](v), err
	}
	readLine := func() (string, error) {
		line, err := r.ReadString('\n')
		if err != nil {
			return "", err
		}
		return line[:len(line)-1], nil
	}

	push := func(v any) { stack = append(stack, v) }
	pop := func() (any, error) {
		if len(stack) == 0 {
			return nil, fmt.Errorf("pytorch pickle: pop on empty stack")
		}
		v := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		return v, nil
	}
	popToMark := func() ([]any, error) {
		for i := len(stack) - 1; i >= 0; i-- {
			if _, ok := stack[i].(pyMark); ok {
				items := append([]any{}, stack[i+1:]...)
				stack = stack[:i]
				return items, nil
			}
		}
		return nil, fmt.Errorf("pytorch pickle: no MARK on stack")
	}
	top := func() (any, error) {
		if len(stack) == 0 {
			return nil, fmt.Errorf("pytorch pickle: top on empty stack")
		}
		return stack[len(stack)-1], nil
	}

	memoNext := 0
	memoize := func() error {
		v, err := top()
		if err != nil {
			return err
		}
		memo[memoNext] = v
		memoNext++
		return nil
	}

	for {
		op, err := readByte()
		if err == io.EOF {
			return nil, fmt.Errorf("pytorch pickle: unexpected EOF before STOP")
		}
		if err != nil {
			return nil, err
		}

		switch op {
		case 0x80:
			if _, err := readByte(); err != nil {
				return nil, err
			}
		case '}':
			push(map[string]any{})
		case '(':
			push(pyMark{})
		case 'X':
			n, err := readUint32LE()
			if err != nil {
				return nil, err
			}
			b, err := readN(int(n))
			if err != nil {
				return nil, err
			}
			push(string(b))
		case 0x8c:
			n, err := readByte()
			if err != nil {
				return nil, err
			}
			b, err := readN(int(n))
			if err != nil {
				return nil, err
			}
			push(string(b))
		case 'q':
			idx, err := readByte()
			if err != nil {
				return nil, err
			}
			v, err := top()
			if err != nil {
				return nil, err
			}
			memo[int(idx)] = v
		case 'r':
			idx, err := readUint32LE()
			if err != nil {
				return nil, err
			}
			v, err := top()
			if err != nil {
				return nil, err
			}
			memo[int(idx)] = v
		case 0x94:
			if err := memoize(); err != nil {
				return nil, err
			}
		case 'h':
			idx, err := readByte()
			if err != nil {
				return nil, err
			}
			v, ok := memo[int(idx)]
			if !ok {
				return nil, fmt.Errorf("pytorch pickle: BINGET of unset memo index %d", idx)
			}
			push(v)
		case 'j':
			idx, err := readUint32LE()
			if err != nil {
				return nil, err
			}
			v, ok := memo[int(idx)]
			if !ok {
				return nil, fmt.Errorf("pytorch pickle: LONG_BINGET of unset memo index %d", idx)
			}
			push(v)
		case 'c':
			mod, err := readLine()
			if err != nil {
				return nil, err
			}
			name, err := readLine()
			if err != nil {
				return nil, err
			}
			push(pyGlobal{Module: mod, Name: name})
		case 0x93:
			name, err := pop()
			if err != nil {
				return nil, err
			}
			mod, err := pop()
			if err != nil {
				return nil, err
			}
			modS, ok1 := mod.(string)
			nameS, ok2 := name.(string)
			if !ok1 || !ok2 {
				return nil, fmt.Errorf("pytorch pickle: STACK_GLOBAL operands not strings")
			}
			push(pyGlobal{Module: modS, Name: nameS})
		case 'K':
			b, err := readByte()
			if err != nil {
				return nil, err
			}
			push(int64(b))
		case 'M':
			v, err := readUint16LE()
			if err != nil {
				return nil, err
			}
			push(int64(v))
		case 'J':
			v, err := readInt32LE()
			if err != nil {
				return nil, err
			}
			push(int64(v))
		case 0x8a:
			n, err := readByte()
			if err != nil {
				return nil, err
			}
			b, err := readN(int(n))
			if err != nil {
				return nil, err
			}
			push(decodeLong1(b))
		case ')':
			push([]any{})
		case 0x85:
			a, err := pop()
			if err != nil {
				return nil, err
			}
			push([]any{a})
		case 0x86:
			b, err := pop()
			if err != nil {
				return nil, err
			}
			a, err := pop()
			if err != nil {
				return nil, err
			}
			push([]any{a, b})
		case 0x87:
			c, err := pop()
			if err != nil {
				return nil, err
			}
			b, err := pop()
			if err != nil {
				return nil, err
			}
			a, err := pop()
			if err != nil {
				return nil, err
			}
			push([]any{a, b, c})
		case 't':
			items, err := popToMark()
			if err != nil {
				return nil, err
			}
			push(items)
		case 0x88:
			push(true)
		case 0x89:
			push(false)
		case 'N':
			push(nil)
		case 'Q':
			pid, err := pop()
			if err != nil {
				return nil, err
			}
			ref, err := resolvePersistentID(pid)
			if err != nil {
				return nil, err
			}
			push(ref)
		case 'R':
			args, err := pop()
			if err != nil {
				return nil, err
			}
			callable, err := pop()
			if err != nil {
				return nil, err
			}
			argsSlice, ok := args.([]any)
			if !ok {
				return nil, fmt.Errorf("pytorch pickle: REDUCE args not a tuple")
			}
			result, err := applyReduce(callable, argsSlice)
			if err != nil {
				return nil, err
			}
			push(result)
		case 'u':
			pairs, err := popToMark()
			if err != nil {
				return nil, err
			}
			if len(pairs)%2 != 0 {
				return nil, fmt.Errorf("pytorch pickle: SETITEMS with odd item count")
			}
			dv, err := top()
			if err != nil {
				return nil, err
			}
			d, ok := dv.(map[string]any)
			if !ok {
				return nil, fmt.Errorf("pytorch pickle: SETITEMS target is not a dict")
			}
			for i := 0; i < len(pairs); i += 2 {
				k, ok := pairs[i].(string)
				if !ok {
					return nil, fmt.Errorf("pytorch pickle: dict key is not a string (%T)", pairs[i])
				}
				d[k] = pairs[i+1]
			}
		case 's':
			v, err := pop()
			if err != nil {
				return nil, err
			}
			k, err := pop()
			if err != nil {
				return nil, err
			}
			dv, err := top()
			if err != nil {
				return nil, err
			}
			d, ok := dv.(map[string]any)
			if !ok {
				return nil, fmt.Errorf("pytorch pickle: SETITEM target is not a dict")
			}
			ks, ok := k.(string)
			if !ok {
				return nil, fmt.Errorf("pytorch pickle: dict key is not a string (%T)", k)
			}
			d[ks] = v
		case 'b':
			if _, err := pop(); err != nil {
				return nil, err
			}
			obj, err := pop()
			if err != nil {
				return nil, err
			}
			push(obj)
		case '.':
			v, err := top()
			if err != nil {
				return nil, err
			}
			return normalizeStateDict(v)
		default:
			return nil, fmt.Errorf("pytorch pickle: unsupported opcode 0x%02x", op)
		}
	}
}

// TODO: add comment
func decodeLong1(b []byte) int64 {
	if len(b) == 0 {
		return 0
	}
	var v int64
	for i := len(b) - 1; i >= 0; i-- {
		v = (v << 8) | int64(b[i])
	}
	if b[len(b)-1]&0x80 != 0 && len(b) < 8 {
		v -= int64(1) << (8 * uint(len(b)))
	}
	return v
}

// TODO: add comment
func resolvePersistentID(pid any) (ptStorageRef, error) {
	tup, ok := pid.([]any)
	if !ok || len(tup) < 5 {
		return ptStorageRef{}, fmt.Errorf("pytorch pickle: unsupported persistent id shape %T", pid)
	}
	tag, _ := tup[0].(string)
	if tag != "storage" {
		return ptStorageRef{}, fmt.Errorf("pytorch pickle: unsupported persistent id tag %q", tag)
	}
	var dtype string
	switch v := tup[1].(type) {
	case pyGlobal:
		dtype = storageDType(v.Name)
	case string:
		dtype = storageDType(v)
	default:
		return ptStorageRef{}, fmt.Errorf("pytorch pickle: unsupported storage type tag %T", tup[1])
	}
	key, ok := tup[2].(string)
	if !ok {
		return ptStorageRef{}, fmt.Errorf("pytorch pickle: storage key is not a string (%T)", tup[2])
	}
	numel, err := toInt64(tup[4])
	if err != nil {
		return ptStorageRef{}, fmt.Errorf("pytorch pickle: storage numel: %w", err)
	}
	return ptStorageRef{DType: dtype, Key: key, NumElems: numel}, nil
}

// TODO: add comment
func storageDType(name string) string {
	const suffix = "Storage"
	if len(name) > len(suffix) && name[len(name)-len(suffix):] == suffix {
		return name[:len(name)-len(suffix)]
	}
	return name
}

// TODO: add comment
func applyReduce(callable any, args []any) (any, error) {
	g, ok := callable.(pyGlobal)
	if !ok {
		return nil, fmt.Errorf("pytorch pickle: REDUCE callable is not a global reference (%T)", callable)
	}
	switch {
	case g.Module == "torch._utils" && (g.Name == "_rebuild_tensor_v2" || g.Name == "_rebuild_tensor"):
		if len(args) < 4 {
			return nil, fmt.Errorf("pytorch pickle: %s called with %d args, want >= 4", g.Name, len(args))
		}
		storage, ok := args[0].(ptStorageRef)
		if !ok {
			return nil, fmt.Errorf("pytorch pickle: %s's storage arg is not a resolved persistent id (%T)", g.Name, args[0])
		}
		offset, err := toInt64(args[1])
		if err != nil {
			return nil, fmt.Errorf("pytorch pickle: %s storage_offset: %w", g.Name, err)
		}
		size, err := toInt64Slice(args[2])
		if err != nil {
			return nil, fmt.Errorf("pytorch pickle: %s size: %w", g.Name, err)
		}
		stride, err := toInt64Slice(args[3])
		if err != nil {
			return nil, fmt.Errorf("pytorch pickle: %s stride: %w", g.Name, err)
		}
		return &ptTensor{Storage: storage, StorageOffset: offset, Shape: size, Stride: stride}, nil
	case g.Module == "collections" && g.Name == "OrderedDict":
		d := map[string]any{}
		if len(args) > 0 {
			if pairs, ok := args[0].([]any); ok {
				for _, p := range pairs {
					pair, ok := p.([]any)
					if !ok || len(pair) != 2 {
						return nil, fmt.Errorf("pytorch pickle: OrderedDict initializer entry is not a (k,v) pair")
					}
					k, ok := pair[0].(string)
					if !ok {
						return nil, fmt.Errorf("pytorch pickle: OrderedDict initializer key is not a string")
					}
					d[k] = pair[1]
				}
			}
		}
		return d, nil
	default:
		return nil, fmt.Errorf("pytorch pickle: unsupported REDUCE target %s.%s", g.Module, g.Name)
	}
}

func toInt64(v any) (int64, error) {
	i, ok := v.(int64)
	if !ok {
		return 0, fmt.Errorf("expected int, got %T", v)
	}
	return i, nil
}

func toInt64Slice(v any) ([]int64, error) {
	items, ok := v.([]any)
	if !ok {
		return nil, fmt.Errorf("expected tuple, got %T", v)
	}
	out := make([]int64, len(items))
	for i, it := range items {
		n, err := toInt64(it)
		if err != nil {
			return nil, err
		}
		out[i] = n
	}
	return out, nil
}

// TODO: add comment
func normalizeStateDict(v any) (map[string]*ptTensor, error) {
	d, ok := v.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("pytorch pickle: top-level object is not a dict (%T)", v)
	}
	out := make(map[string]*ptTensor, len(d))
	for k, val := range d {
		if t, ok := val.(*ptTensor); ok {
			t.Name = k
			out[k] = t
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("pytorch pickle: no tensors found in state_dict")
	}
	return out, nil
}
