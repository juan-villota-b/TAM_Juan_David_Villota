// Package tamw reads the compact tensor format written by tools/export_mnist.py.
package tamw

import (
	"encoding/binary"
	"fmt"
	"math"
)

const magic = "TAMW"

// Tensor is one named, row-major float32 block.
type Tensor struct {
	Name  string
	Shape []int
	Data  []float32
}

// File is a parsed TAMW blob.
type File struct {
	Tensors map[string]*Tensor
}

// Parse decodes a TAMW blob.
func Parse(blob []byte) (*File, error) {
	if len(blob) < 12 || string(blob[:4]) != magic {
		return nil, fmt.Errorf("tamw: bad magic")
	}
	version := binary.LittleEndian.Uint32(blob[4:8])
	if version != 1 {
		return nil, fmt.Errorf("tamw: unsupported version %d", version)
	}
	count := int(binary.LittleEndian.Uint32(blob[8:12]))
	off := 12
	out := &File{Tensors: make(map[string]*Tensor, count)}

	for i := 0; i < count; i++ {
		if off+4 > len(blob) {
			return nil, fmt.Errorf("tamw: truncated name length")
		}
		nameLen := int(binary.LittleEndian.Uint32(blob[off : off+4]))
		off += 4
		if off+nameLen > len(blob) {
			return nil, fmt.Errorf("tamw: truncated name")
		}
		name := string(blob[off : off+nameLen])
		off += nameLen

		if off+4 > len(blob) {
			return nil, fmt.Errorf("tamw: truncated rank")
		}
		rank := int(binary.LittleEndian.Uint32(blob[off : off+4]))
		off += 4
		if rank < 0 || rank > 8 {
			return nil, fmt.Errorf("tamw: invalid rank %d", rank)
		}

		shape := make([]int, rank)
		total := 1
		for d := 0; d < rank; d++ {
			if off+4 > len(blob) {
				return nil, fmt.Errorf("tamw: truncated dim")
			}
			dim := int(binary.LittleEndian.Uint32(blob[off : off+4]))
			off += 4
			if dim < 0 {
				return nil, fmt.Errorf("tamw: negative dim")
			}
			shape[d] = dim
			total *= dim
		}

		need := total * 4
		if off+need > len(blob) {
			return nil, fmt.Errorf("tamw: truncated data for %q", name)
		}
		data := make([]float32, total)
		for j := 0; j < total; j++ {
			bits := binary.LittleEndian.Uint32(blob[off+j*4 : off+j*4+4])
			data[j] = math.Float32frombits(bits)
		}
		off += need

		out.Tensors[name] = &Tensor{Name: name, Shape: shape, Data: data}
	}
	return out, nil
}

// Get returns a tensor by name and fails loudly when missing.
func (f *File) Get(name string) (*Tensor, error) {
	t, ok := f.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("tamw: missing tensor %q", name)
	}
	return t, nil
}

// GetShape returns a tensor and validates its exact shape.
func (f *File) GetShape(name string, shape ...int) (*Tensor, error) {
	t, err := f.Get(name)
	if err != nil {
		return nil, err
	}
	if len(t.Shape) != len(shape) {
		return nil, fmt.Errorf("tamw: %q rank %d, want %d", name, len(t.Shape), len(shape))
	}
	for i := range shape {
		if t.Shape[i] != shape[i] {
			return nil, fmt.Errorf("tamw: %q shape %v, want %v", name, t.Shape, shape)
		}
	}
	return t, nil
}
