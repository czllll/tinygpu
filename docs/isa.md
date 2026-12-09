# TinyGPU v0.3 ISA Specification

This document is the normative description of the TinyGPU v0.3 instruction
set: the v0.1 scalar ISA, the v0.2 SIMD vector extension, and the v0.3
multi-core control instructions. The Python simulator in `simulator/tinygpu/`
implements this specification and is intended to be the behavioural reference
for a future SystemVerilog implementation.

## 1. Machine model

| Parameter | Value |
| --- | --- |
| General-purpose registers | 16 (`R0`–`R15`), 32 bit |
| Zero register | `R0` reads as 0; writes are ignored |
| Data address space | 64 KiB (0x0000–0xFFFF) |
| Address width | 16 bit |
| Addressable unit | 1 byte |
| Byte order | Little endian |
| Instruction width | 32 bit, fixed |
| ALU width | 32 bit |
| Vector registers | 16 (`V0`–`V15`), 128 bit each |
| Vector lanes | 4 × 32 bit per register |
| Word accesses | 32 bit, 4-byte aligned |
| Vector accesses | 128 bit, 16-byte aligned |
| Execution cores | Configurable per machine (default 4) |
| Memory sharing | All cores share one 64 KiB data memory |
| Program model | SPMD: every core runs the same program |
| Execution order | Deterministic scheduler; ascending core id per cycle |
| Program counter | Index of the current instruction (not a byte address) |

All arithmetic results are reduced modulo 2³². Signed values use 32-bit
two's-complement representation. Signed and unsigned interpretations share
the same bit pattern.

## 2. Instruction formats

Bits are numbered from 31 (most significant) to 0 (least significant).

### R-Type — register operands

```text
31      26 25    22 21    18 17    14 13              0
+----------+--------+--------+--------+----------------+
|  OPCODE  |   RD   |   RS1  |   RS2  |   RESERVED     |
+----------+--------+--------+--------+----------------+
    6 bit     4 bit    4 bit    4 bit      14 bit (zero)
```

### I-Type — register + immediate

```text
31      26 25    22 21    18 17                    0
+----------+--------+--------+----------------------+
|  OPCODE  |   RD   |   RS1  |      IMMEDIATE       |
+----------+--------+--------+----------------------+
    6 bit     4 bit    4 bit         18 bit signed
```

### M-Type — memory access

```text
31      26 25    22 21    18 17                    0
+----------+--------+--------+----------------------+
|  OPCODE  |   RD   |  BASE  |       OFFSET         |
+----------+--------+--------+----------------------+
    6 bit     4 bit    4 bit         18 bit signed
```

For `LOAD`, `RD` is the destination. For `STORE`, `RD` is the source.
`BASE` is the register containing the base address.

### B-Type — branches

```text
31      26 25    22 21    18 17                    0
+----------+--------+--------+----------------------+
|  OPCODE  |   RS1  |   RS2  |       OFFSET         |
+----------+--------+--------+----------------------+
    6 bit     4 bit    4 bit         18 bit signed
```

The PRD's suggested three formats cannot represent a branch with two source
registers and an offset in 32 bits. B-Type was added to resolve this conflict;
see `design_decisions.md` (DD-001).

### N-Type — no operands

```text
31      26 25                                          0
+----------+--------------------------------------------+
|  OPCODE  |                 RESERVED (zero)            |
+----------+--------------------------------------------+
    6 bit                     26 bit
```

Unused fields, reserved bits, and unused immediate bits must be zero in a
canonical instruction. The decoder rejects non-zero reserved bits.

## 3. Opcode map

| Opcode | Mnemonic | Format | Meaning |
| ---: | --- | --- | --- |
| 0x01 | `MOV` | R | `Rd = Rs1` |
| 0x02 | `LI` | I | `Rd = sign_extend(imm18)` |
| 0x03 | `ADD` | R | `Rd = Rs1 + Rs2` |
| 0x04 | `SUB` | R | `Rd = Rs1 - Rs2` |
| 0x05 | `MUL` | R | `Rd = low32(Rs1 * Rs2)` |
| 0x06 | `DIV` | R | `Rd = signed(Rs1) / signed(Rs2)` |
| 0x07 | `ADDI` | I | `Rd = Rs1 + sign_extend(imm18)` |
| 0x08 | `AND` | R | `Rd = Rs1 & Rs2` |
| 0x09 | `OR` | R | `Rd = Rs1 \| Rs2` |
| 0x0A | `XOR` | R | `Rd = Rs1 ^ Rs2` |
| 0x0B | `NOT` | R | `Rd = ~Rs1` |
| 0x0C | `SHL` | R | `Rd = Rs1 << (Rs2 & 31)` |
| 0x0D | `SHR` | R | `Rd = Rs1 >> (Rs2 & 31)` (logical) |
| 0x0E | `SAR` | R | `Rd = signed(Rs1) >> (Rs2 & 31)` |
| 0x0F | `LOAD` | M | `Rd = mem32[Rs1 + offset]` |
| 0x10 | `STORE` | M | `mem32[Rs1 + offset] = Rd` |
| 0x11 | `JMP` | I | `PC = PC + 1 + offset` |
| 0x12 | `BEQ` | B | branch if `Rs1 == Rs2` |
| 0x13 | `BNE` | B | branch if `Rs1 != Rs2` |
| 0x14 | `HALT` | N | stop execution |
| 0x15 | `LUI` | I | `Rd = (imm18 & 0x3FFFF) << 14` |
| 0x16 | `VMOV` | R | vector copy |
| 0x17 | `VLI` | I | broadcast sign-extended immediate to all lanes |
| 0x18 | `VADD` | R | lane-wise add |
| 0x19 | `VSUB` | R | lane-wise subtract |
| 0x1A | `VMUL` | R | lane-wise multiply (low 32 bits) |
| 0x1B | `VDIV` | R | lane-wise signed divide |
| 0x1C | `VAND` | R | lane-wise bitwise AND |
| 0x1D | `VOR` | R | lane-wise bitwise OR |
| 0x1E | `VXOR` | R | lane-wise bitwise XOR |
| 0x1F | `VNOT` | R | lane-wise bitwise NOT |
| 0x20 | `VSHL` | R | lane-wise logical left shift |
| 0x21 | `VSHR` | R | lane-wise logical right shift |
| 0x22 | `VSAR` | R | lane-wise arithmetic right shift |
| 0x23 | `VBCAST` | R | broadcast scalar to vector |
| 0x24 | `VEXTRACT` | R | extract one vector lane to a scalar register |
| 0x25 | `VINSERT` | R | insert a scalar register into one vector lane |
| 0x26 | `VLOAD` | M | load 128 bits into a vector register |
| 0x27 | `VSTORE` | M | store 128 bits from a vector register |
| 0x28 | `CSRR` | I | read a control/status register |
| 0x29 | `BAR` | N | wait until all non-halted cores reach a barrier |

Vector instructions reuse the scalar formats. `VEXTRACT` and `VINSERT` use the
`rs2` field as a lane index (0–3). The full vector specification is in
[`simd.md`](simd.md).

`LUI` is a v0.1 extension used by the assembler to materialise 32-bit
constants. It is fully specified here and implemented by the core.

## 4. Instruction semantics

Notation:

- `imm18` is the 18-bit field interpreted as a signed two's-complement value
  in the range −131072 … 131071.
- `u32(x)` means `x & 0xFFFFFFFF`.
- `s32(x)` means the two's-complement interpretation of `u32(x)`.
- `PC` is the index of the instruction being executed.
- Unless stated otherwise `PC_next = PC + 1`. The next instruction is fetched
  only after all state updates for the current instruction are complete.

### Data movement

```text
MOV  Rd, Rs1        Rd = u32(R[Rs1]); PC = PC + 1
LI   Rd, imm        Rd = u32(imm18);  PC = PC + 1
LUI  Rd, imm        Rd = (imm18 & 0x3FFFF) << 14; PC = PC + 1
```

For `LI`, the sign bit of the 18-bit field is extended through bit 31. For
example, `LI R1, -1` produces `0xFFFFFFFF`.

> Assembler note: `LI` with a value outside the signed 18-bit range is a
> pseudo-instruction that expands to `LUI` + `ADDI`. The ISA-level `LI`
> instruction itself always loads an 18-bit signed immediate.

### Arithmetic

```text
ADD  Rd, Rs1, Rs2   Rd = u32(R[Rs1] + R[Rs2])
SUB  Rd, Rs1, Rs2   Rd = u32(R[Rs1] - R[Rs2])
MUL  Rd, Rs1, Rs2   Rd = u32(R[Rs1] * R[Rs2])
DIV  Rd, Rs1, Rs2   Rd = u32(s32(R[Rs1]) / s32(R[Rs2]))  (truncate toward zero)
ADDI Rd, Rs1, imm   Rd = u32(R[Rs1] + imm18)
```

- `DIV` raises a `DivideByZeroError` when `s32(R[Rs2]) == 0`.
- `INT32_MIN / -1` wraps to `INT32_MIN` (`0x80000000`), matching two's
  complement hardware.
- Signed division truncates toward zero, so `-7 / 2 == -3`.

### Logic

```text
AND  Rd, Rs1, Rs2   Rd = R[Rs1] & R[Rs2]
OR   Rd, Rs1, Rs2   Rd = R[Rs1] | R[Rs2]
XOR  Rd, Rs1, Rs2   Rd = R[Rs1] ^ R[Rs2]
NOT  Rd, Rs1        Rd = ~R[Rs1]
SHL  Rd, Rs1, Rs2   Rd = u32(R[Rs1] << (R[Rs2] & 31))
SHR  Rd, Rs1, Rs2   Rd = R[Rs1] >> (R[Rs2] & 31)
SAR  Rd, Rs1, Rs2   Rd = u32(s32(R[Rs1]) >> (R[Rs2] & 31))
```

Shift amounts use the low five bits of the second source register, giving the
hardware-natural range 0–31.

### Memory

```text
LOAD  Rd, [Rs1 + offset]   address = R[Rs1] + offset
                           require 0 <= address <= 0xFFFF
                           require address % 4 == 0
                           Rd = little_endian_u32(mem[address .. address+3])

STORE Rd, [Rs1 + offset]   address = R[Rs1] + offset
                           require 0 <= address <= 0xFFFF
                           require address % 4 == 0
                           mem[address .. address+3] = little_endian_u32(R[Rd])
```

- The effective address is computed with ordinary integer arithmetic; a
  negative or oversized result is an address error rather than a wrap.
- Scalar loads and stores support 4-byte-aligned 32-bit accesses.
- `VLOAD`/`VSTORE` transfer 128 bits and require 16-byte alignment.
- Loads and stores are logged by the simulator for debugging.

### Control flow

```text
JMP offset         PC = PC + 1 + offset
BEQ Rs1, Rs2, off  if R[Rs1] == R[Rs2]: PC = PC + 1 + off
                   else:                 PC = PC + 1
BNE Rs1, Rs2, off  if R[Rs1] != R[Rs2]: PC = PC + 1 + off
                   else:                 PC = PC + 1
HALT               halted = True; PC = PC + 1
```

- Offsets are measured in instructions and are relative to the instruction
  following the branch.
- A target outside `0 <= PC < len(program)` raises `ProgramCounterError` on the
  next fetch.
- `HALT` is permanent: stepping a halted core raises `ExecutionHaltedError`.

### Multi-core control

```text
CSRR Rd, CSR       R[Rd] = CSR value
BAR                wait until every non-halted core reaches a barrier
```

`CSRR` supports two read-only selectors:

| Value | Name | Meaning |
| ---: | --- | --- |
| 0 | `CORE_ID` | Index of the executing core (`0..core_count-1`) |
| 1 | `CORE_COUNT` | Number of cores in the machine |

Unknown selectors and non-zero `rs1` bits are invalid. The assembler also
accepts `COREID` for `CORE_ID` and `NCORES` for `CORE_COUNT`.

`BAR` has no fields. In a multi-core machine it sets a per-core waiting flag
and leaves the PC on the barrier; the scheduler advances every waiting core
past the barrier once all non-halted cores have arrived. A halted core counts
as arrived. In a single-core machine `BAR` is a no-op. See
[`scheduling.md`](scheduling.md) for the complete scheduler contract.

## 5. Encoding

A word is assembled as:

```text
word = (opcode << 26)
     | (field_a << shift_a)
     | (field_b << shift_b)
     | ...
```

Field positions per format:

| Format | Bits 25:22 | Bits 21:18 | Bits 17:14 | Bits 17:0 |
| --- | --- | --- | --- | --- |
| R | `rd` | `rs1` | `rs2` | reserved = 0 |
| I | `rd` | `rs1` | — | `imm18` |
| M | `rd` | `base` | — | `offset18` |
| B | `rs1` | `rs2` | — | `offset18` |
| N | reserved = 0 | reserved = 0 | reserved = 0 | reserved = 0 |

Encoding examples:

| Assembly | Encoding |
| --- | --- |
| `ADD R3, R1, R2` | `0x0CC48000` |
| `LI R1, 10` | `0x0840000A` |
| `LOAD R3, [R1 + 4]` | `0x3CC40004` |
| `BEQ R1, R2, 3` | `0x48480003` |
| `HALT` | `0x50000000` |
| `CSRR R1, CORE_ID` | `0xA0400000` |
| `BAR` | `0xA4000000` |

The decoder enforces the field constraints above. For every canonical
instruction `i`, the simulator guarantees:

```python
Instruction.decode(i.encode()) == i
```

## 6. Exceptions

| Condition | Exception |
| --- | --- |
| Register index not in 0–15 | `RegisterIndexError` |
| Core index outside the machine | `CoreIndexError` |
| Vector index not in 0–15 | `VectorIndexError` |
| Lane index not in 0–3 | `LaneIndexError` |
| Address outside 64 KiB | `AddressOutOfRangeError` |
| 32-bit access not 4-byte aligned | `UnalignedAccessError` |
| 128-bit access not 16-byte aligned | `UnalignedAccessError` |
| `DIV`/`VDIV` by zero | `DivideByZeroError` |
| Unknown opcode | `IllegalOpcodeError` |
| Invalid/reserved instruction fields | `IllegalInstructionError` |
| PC outside program | `ProgramCounterError` |
| Step after `HALT` | `ExecutionHaltedError` |
| Step a core waiting at `BAR` | `BarrierWaitError` |
| `run()` budget exhausted | `MaxStepsExceededError` |

## 7. Assembly syntax

```asm
# comment (also ';' comments)
label:
label: instruction
LI     R1, 10
LI     R2, 0x14
ADDI   R3, R1, -1
LOAD   R4, [R1 + 4]
STORE  R4, [R1]
BEQ    R1, R2, label
BNE    R1, R0, 4
JMP    label
HALT

VLI     V1, 10
VADD    V2, V1, V3
VSTORE  V2, [R1 + 16]
VEXTRACT R5, V2, 3

CSRR    R1, CORE_ID
CSRR    R2, NCORES
BAR
```

Immediates accept decimal and hexadecimal, with an optional sign. Scalar
register names are case-insensitive (`R1`, `r1`) and vector register names are
case-insensitive (`V1`, `v1`). Mnemonics are case-insensitive. Labels are
case-sensitive and must start with a letter or underscore.

Jump and branch operands may be a label or a numeric instruction offset.
Labels are resolved after `LI` pseudo-instruction expansion, so offsets and
labels always count encoded instructions, not source lines.
