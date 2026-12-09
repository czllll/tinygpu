# TinyGPU v0.2 SIMD Extension

v0.2 adds a four-lane SIMD vector unit without changing the scalar ISA. Every
v0.1 program continues to execute exactly as before. In v0.3 every execution
core has its own private vector register file; SIMD itself is unchanged.

This document is the normative specification for the vector extension. The
base scalar ISA remains defined in [`isa.md`](isa.md).

## 1. Vector machine model

| Parameter | Value |
| --- | --- |
| Vector registers | 16 (`V0`–`V15`) |
| Vector width | 128 bit |
| Lanes per vector | 4 |
| Lane width | 32 bit |
| Lane arithmetic | Same two's-complement rules as the scalar ALU |
| Vector memory access | 128 bit (four little-endian words) |
| Vector memory alignment | 16 byte |
| `V0` | Ordinary vector register (not a zero register) |

Vector instructions reuse the existing 32-bit instruction formats. The opcode
determines whether an encoded register field names a scalar register or a
vector register:

- Pure vector instructions: `Vd`, `Vs1`, `Vs2` name `V0`–`V15`.
- Mixed instructions: `VBCAST`, `VEXTRACT`, and `VINSERT` combine one scalar
  register and one vector register.
- `VLOAD`/`VSTORE` use a vector register and a scalar base-address register.

`VEXTRACT` and `VINSERT` use the `rs2` field as a 2-bit lane index (`0`–`3`).
The decoder rejects lane values outside that range.

## 2. Vector instructions

| Opcode | Mnemonic | Format | Operation |
| ---: | --- | --- | --- |
| 0x16 | `VMOV` | R | `Vd ← Vs1` |
| 0x17 | `VLI` | I | all lanes of `Vd` ← sign-extended 18-bit immediate |
| 0x18 | `VADD` | R | lane-wise `Vs1 + Vs2` |
| 0x19 | `VSUB` | R | lane-wise `Vs1 - Vs2` |
| 0x1A | `VMUL` | R | lane-wise low 32 bits of `Vs1 * Vs2` |
| 0x1B | `VDIV` | R | lane-wise signed division, truncate toward zero |
| 0x1C | `VAND` | R | lane-wise bitwise AND |
| 0x1D | `VOR` | R | lane-wise bitwise OR |
| 0x1E | `VXOR` | R | lane-wise bitwise XOR |
| 0x1F | `VNOT` | R | lane-wise bitwise NOT |
| 0x20 | `VSHL` | R | lane-wise logical left shift by `Rs2 & 31` |
| 0x21 | `VSHR` | R | lane-wise logical right shift |
| 0x22 | `VSAR` | R | lane-wise arithmetic right shift |
| 0x23 | `VBCAST` | R | broadcast scalar `Rs1` to all lanes of `Vd` |
| 0x24 | `VEXTRACT` | R | `Rd ← V[Vs1][lane]` |
| 0x25 | `VINSERT` | R | `V[Vd][lane] ← Rs1` |
| 0x26 | `VLOAD` | M | `Vd ← mem128[Rs1 + offset]` |
| 0x27 | `VSTORE` | M | `mem128[Rs1 + offset] ← Vd` |

For `VEXTRACT`, `Rd` is a scalar register. For `VINSERT`, `Rd` is a vector
register. For `VBCAST`, `Rd` is a vector register and `Rs1` is a scalar
register. For `VLOAD`/`VSTORE`, `Rd` is a vector register and `Rs1` is a scalar
base register.

## 3. Semantics

### Vector movement

```text
VMOV  Vd, Vs1          Vd ← Vs1
VLI   Vd, imm          Vd.lane[i] ← sign_extend_18(imm) for i in 0..3
VBCAST Vd, Rs1         Vd.lane[i] ← R[Rs1] for i in 0..3
VEXTRACT Rd, Vs1, lane Rd ← V[Vs1].lane[lane]
VINSERT Vd, Rs1, lane  Vd.lane[lane] ← R[Rs1]
```

`VINSERT` preserves all other lanes of `Vd`.

### Lane-wise arithmetic and logic

For every lane `i` in `0..3`:

```text
VADD  Vd, Vs1, Vs2   Vd[i] = u32(Vs1[i] + Vs2[i])
VSUB  Vd, Vs1, Vs2   Vd[i] = u32(Vs1[i] - Vs2[i])
VMUL  Vd, Vs1, Vs2   Vd[i] = u32(Vs1[i] * Vs2[i])
VDIV  Vd, Vs1, Vs2   Vd[i] = u32(s32(Vs1[i]) / s32(Vs2[i]))
VAND  Vd, Vs1, Vs2   Vd[i] = Vs1[i] & Vs2[i]
VOR   Vd, Vs1, Vs2   Vd[i] = Vs1[i] | Vs2[i]
VXOR  Vd, Vs1, Vs2   Vd[i] = Vs1[i] ^ Vs2[i]
VNOT  Vd, Vs1        Vd[i] = ~Vs1[i]
VSHL  Vd, Vs1, Vs2   Vd[i] = u32(Vs1[i] << (Vs2[i] & 31))
VSHR  Vd, Vs1, Vs2   Vd[i] = Vs1[i] >> (Vs2[i] & 31)
VSAR  Vd, Vs1, Vs2   Vd[i] = u32(s32(Vs1[i]) >> (Vs2[i] & 31))
```

`VDIV` raises `DivideByZeroError` if **any** divisor lane is zero. The
destination vector is not updated when the instruction faults.

### Vector memory

```text
address = R[Rs1] + offset
require address % 16 == 0
require 0 <= address and address + 16 <= 0x10000

VLOAD  Vd, [Rs1 + offset]   Vd ← little_endian_u32x4(mem[address])
VSTORE Vd, [Rs1 + offset]   mem[address] ← little_endian_u32x4(Vd)
```

Vector loads and stores are logged as four consecutive 32-bit accesses at
`address + 0`, `+4`, `+8`, and `+12`.

## 4. Assembly syntax

```asm
VLI     V1, 10
VLI     V2, 20
VADD    V3, V1, V2
VMUL    V4, V3, V2
VSTORE  V4, [R1]
VLOAD   V5, [R1]

VEXTRACT R2, V5, 0
VINSERT  V5, R2, 3
VBCAST   V6, R2
VMOV     V7, V6
VNOT     V8, V7
```

Vector registers are case-insensitive (`V1`, `v1`). Lane operands must be
integer literals in `0..3`.

## 5. API

```python
gpu.read_vector("V1")  # (lane0, lane1, lane2, lane3)
gpu.read_vector_lane("V1", 2)
gpu.write_vector("V1", [1, 2, 3, 4])
gpu.write_vector("V1", 7)  # broadcast
gpu.write_vector_lane("V1", 2, 99)
gpu.dump_vectors(nonzero_only=True)
```

`read_vector` and `write_vector` accept both names (`"V1"`) and integer
indices (`1`). `write_vector` with an integer broadcasts to all four lanes.

## 6. Example

```asm
# All lanes compute (10 + 20) * 20 = 600.
LI R1, 0
VLI V1, 10
VLI V2, 20
VADD V3, V1, V2
VMUL V4, V3, V2
VSTORE V4, [R1]
VLOAD V5, [R1]
VEXTRACT R2, V5, 0
HALT
```

Result:

```text
V3 = [30, 30, 30, 30]
V4 = [600, 600, 600, 600]
V5 = [600, 600, 600, 600]
R2 = 600
```

Run it with:

```bash
python scripts/run_example.py examples/simd.asm
```

## 7. Current SIMD limitations

- Four lanes only; no configurable vector length.
- No vector comparisons, predication, or vector branches.
- No horizontal reductions; use `VEXTRACT` plus scalar instructions.
- No vector shuffle/permute beyond lane extract and insert.
- No floating point.
- Vector arithmetic still executes functionally, not cycle-accurately.
