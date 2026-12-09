# TinyGPU Instruction Reference

This reference lists every v0.3 instruction, its assembly syntax, operands,
semantics, and exceptions. The normative bit layouts are in `isa.md`.

Conventions:

- `Rd`, `Rs1`, `Rs2`, `Rbase` are register names `R0`–`R15`.
- `imm` is a signed 18-bit immediate where noted.
- `offset` is a signed 18-bit offset in **instructions**.
- All results are truncated to 32 bits.
- Unless stated otherwise, `PC ← PC + 1`.

## Data movement

### `MOV Rd, Rs1`

- Format: R-Type.
- Operation: `Rd ← Rs1`.
- Side effects: register write; writing `R0` is ignored.
- Exceptions: invalid register index.

### `LI Rd, imm`

- Format: I-Type (`Rs1 = 0`).
- Operation: `Rd ← sign_extend_18(imm)`.
- Range (instruction): −131072 … 131071.
- Assembler extension: if the source immediate does not fit 18 signed bits,
  the assembler emits `LUI Rd, upper` followed by `ADDI Rd, Rd, lower`, which
  can materialise any 32-bit value.
- Side effects: register write.
- Exceptions: immediate outside 18-bit signed range (direct instruction),
  invalid register index.

### `LUI Rd, imm`

- Format: I-Type (`Rs1 = 0`).
- Operation: `Rd ← (imm & 0x3FFFF) << 14`.
- Meaning: load an 18-bit value into the upper bits of a register.
- Assembler accepts either a signed 18-bit value or a raw bit pattern in
  0 … 0x3FFFF; patterns above 0x1FFFF are converted to the equivalent signed
  field value.
- Side effects: register write.
- Exceptions: invalid register index, value outside the accepted range.

## Arithmetic

### `ADD Rd, Rs1, Rs2`

- Format: R-Type.
- Operation: `Rd ← (Rs1 + Rs2) & 0xFFFFFFFF`.
- Side effects: register write.

### `SUB Rd, Rs1, Rs2`

- Format: R-Type.
- Operation: `Rd ← (Rs1 − Rs2) & 0xFFFFFFFF`.
- Side effects: register write.

### `MUL Rd, Rs1, Rs2`

- Format: R-Type.
- Operation: `Rd ← low32(Rs1 × Rs2)`.
- Side effects: register write.

### `DIV Rd, Rs1, Rs2`

- Format: R-Type.
- Operation: signed division of the two's-complement values, truncated toward
  zero, result stored as a 32-bit pattern.
- `INT32_MIN / −1` wraps to `INT32_MIN`.
- Exceptions: `DivideByZeroError` when the divisor is zero.
- Side effects: register write.

### `ADDI Rd, Rs1, imm`

- Format: I-Type.
- Operation: `Rd ← (Rs1 + sign_extend_18(imm)) & 0xFFFFFFFF`.
- Side effects: register write.
- Exceptions: immediate outside 18-bit signed range.

## Logic

### `AND Rd, Rs1, Rs2`

- Format: R-Type.
- Operation: `Rd ← Rs1 & Rs2`.

### `OR Rd, Rs1, Rs2`

- Format: R-Type.
- Operation: `Rd ← Rs1 | Rs2`.

### `XOR Rd, Rs1, Rs2`

- Format: R-Type.
- Operation: `Rd ← Rs1 ^ Rs2`.

### `NOT Rd, Rs1`

- Format: R-Type (`Rs2 = 0`).
- Operation: `Rd ← ~Rs1`, truncated to 32 bits.

### `SHL Rd, Rs1, Rs2`

- Format: R-Type.
- Operation: `Rd ← (Rs1 << (Rs2 & 31)) & 0xFFFFFFFF`.
- Shift amount uses the low five bits of `Rs2`.

### `SHR Rd, Rs1, Rs2`

- Format: R-Type.
- Operation: logical right shift by `Rs2 & 31`; zeroes are shifted in.

### `SAR Rd, Rs1, Rs2`

- Format: R-Type.
- Operation: arithmetic right shift of the signed 32-bit value by
  `Rs2 & 31`; the sign bit is replicated.

## Memory

### `LOAD Rd, [Rbase + offset]`

- Format: M-Type.
- Effective address: `addr ← Rbase + offset` (ordinary integer arithmetic).
- Operation: `Rd ← little_endian_u32(mem[addr .. addr+3])`.
- Requirements: `0 <= addr <= 0xFFFF`, `addr % 4 == 0`.
- Side effects: register write, memory read log entry.
- Exceptions: `AddressOutOfRangeError`, `UnalignedAccessError`.

Assembler forms:

```asm
LOAD R3, [R1 + 4]
LOAD R3, [R1 - 4]
LOAD R3, [R1]
LOAD R3, R1 + 4
LOAD R3, 4(R1)
```

### `STORE Rd, [Rbase + offset]`

- Format: M-Type; here `Rd` is the **source** register.
- Effective address: `addr ← Rbase + offset`.
- Operation: `mem[addr .. addr+3] ← little_endian_u32(Rd)`.
- Requirements: `0 <= addr <= 0xFFFF`, `addr % 4 == 0`.
- Side effects: memory write log entry.
- Exceptions: `AddressOutOfRangeError`, `UnalignedAccessError`.

## Control flow

### `JMP offset`

- Format: I-Type (`Rd = Rs1 = 0`).
- Operation: `PC ← PC + 1 + offset`.
- The target is an instruction index and must be inside the loaded program.
- Exceptions: `ProgramCounterError` on the next fetch if the target is outside
  the program.

### `BEQ Rs1, Rs2, offset`

- Format: B-Type.
- Operation: if `Rs1 == Rs2`, `PC ← PC + 1 + offset`; otherwise
  `PC ← PC + 1`.
- Exceptions: `ProgramCounterError` on the next fetch if the target is outside
  the program.

### `BNE Rs1, Rs2, offset`

- Format: B-Type.
- Operation: if `Rs1 != Rs2`, `PC ← PC + 1 + offset`; otherwise
  `PC ← PC + 1`.

### `HALT`

- Format: N-Type.
- Operation: set `halted = True`; `PC ← PC + 1`.
- Any subsequent `step()` raises `ExecutionHaltedError`.
- `run()` returns normally after HALT.

## Vector data movement

### `VMOV Vd, Vs1`

- Format: R-Type.
- Operation: all four lanes of `Vd` ← `Vs1`.
- `V0` is an ordinary vector register.

### `VLI Vd, imm`

- Format: I-Type.
- Operation: every lane of `Vd` ← sign-extended 18-bit `imm`.
- The immediate is narrow; load a full 32-bit value into a scalar register and
  use `VBCAST` when needed.

### `VBCAST Vd, Rs1`

- Format: R-Type.
- Operation: every lane of `Vd` ← `R[Rs1]`.
- `Rs1` names a scalar register; `Vd` names a vector register.

### `VEXTRACT Rd, Vs1, lane`

- Format: R-Type, with `rs2` holding the lane index.
- Operation: `R[Rd] ← V[Vs1].lane[lane]`, where `lane` is 0–3.
- `Rd` names a scalar register.

### `VINSERT Vd, Rs1, lane`

- Format: R-Type, with `rs2` holding the lane index.
- Operation: `V[Vd].lane[lane] ← R[Rs1]`; other lanes are preserved.
- `Vd` names a vector register; `Rs1` names a scalar register.

## Vector arithmetic

All vector arithmetic is lane-wise. `Vd`, `Vs1`, and `Vs2` are vector
registers.

### `VADD Vd, Vs1, Vs2`

- Operation: `Vd[i] = u32(Vs1[i] + Vs2[i])`.

### `VSUB Vd, Vs1, Vs2`

- Operation: `Vd[i] = u32(Vs1[i] - Vs2[i])`.

### `VMUL Vd, Vs1, Vs2`

- Operation: low 32 bits of the unsigned product.

### `VDIV Vd, Vs1, Vs2`

- Operation: signed division, truncated toward zero.
- Any zero divisor lane raises `DivideByZeroError`; `Vd` is not updated.
- `0x80000000 / -1` produces `0x80000000`.

## Vector logic and shifts

### `VAND Vd, Vs1, Vs2`

- Operation: lane-wise bitwise AND.

### `VOR Vd, Vs1, Vs2`

- Operation: lane-wise bitwise OR.

### `VXOR Vd, Vs1, Vs2`

- Operation: lane-wise bitwise XOR.

### `VNOT Vd, Vs1`

- Operation: lane-wise bitwise NOT.

### `VSHL Vd, Vs1, Vs2`

- Operation: `Vd[i] = u32(Vs1[i] << (Vs2[i] & 31))`.

### `VSHR Vd, Vs1, Vs2`

- Operation: `Vd[i] = Vs1[i] >> (Vs2[i] & 31)`.

### `VSAR Vd, Vs1, Vs2`

- Operation: `Vd[i] = u32(s32(Vs1[i]) >> (Vs2[i] & 31))`.

## Vector memory

### `VLOAD Vd, [Rbase + offset]`

- Format: M-Type.
- Operation: read four little-endian 32-bit words from
  `R[Rbase] + offset` into the four lanes of `Vd`.
- Requires 16-byte alignment and the full 128-bit transfer must fit in memory.
- Logged as four consecutive 32-bit reads.

### `VSTORE Vd, [Rbase + offset]`

- Format: M-Type.
- Operation: write the four lanes of `Vd` as little-endian 32-bit words.
- Requires 16-byte alignment and the full 128-bit transfer must fit in memory.
- Logged as four consecutive 32-bit writes.

## Multi-core control

### `CSRR Rd, CSR`

- Format: I-Type; the immediate field selects the control register.
- Operation: `R[Rd] ← CSR[selector]`.
- Supported read-only selectors:
  - `CORE_ID` (`0`): index of the executing core.
  - `CORE_COUNT` (`1`): number of cores in the machine.
- Assembler aliases: `COREID` for `CORE_ID`, `NCORES` for `CORE_COUNT`.
- Numeric selectors are accepted. Unknown selectors are rejected by the
  assembler, constructor, and decoder.
- `rs1` must be zero.

### `BAR`

- Format: N-Type; no operands.
- Operation: signal that this core has reached a machine-wide barrier.
- In a multi-core machine the PC stays on `BAR` and the core issues nothing
  until every non-halted core has arrived. The scheduler then advances every
  waiting core past the barrier.
- A halted core counts as arrived.
- In a single-core core, `BAR` is a no-op.
- Stepping a waiting core directly raises `BarrierWaitError`.
- Full scheduling semantics: [`scheduling.md`](scheduling.md).

## Pseudo-instructions

| Source | Expansion |
| --- | --- |
| `LI Rd, imm` with `imm` outside −131072 … 131071 | `LUI Rd, upper`; `ADDI Rd, Rd, lower` |

The expansion preserves the 32-bit value of `imm & 0xFFFFFFFF`. Labels count
the expanded instructions, so branches and jumps remain correct.
