# Design Decisions

This record captures the architecture decisions taken while implementing
TinyGPU v0.1 through v0.3, including the alternatives considered. Where the
PRD left a choice open or contained an internal conflict, the resolution is
documented here rather than silently changed.

## DD-001: Add a B-Type format for conditional branches

**Context.** The PRD suggested R-, I-, and M-Type formats. Conditional
branches such as `BEQ R1, R2, offset` need two source registers and an 18-bit
offset. R-Type has two registers but no offset; I/M-Type have an offset but
only one register field. Encoding the second register in the `rd` field would
work but makes the format inconsistent and error-prone.

**Decision.** Introduce a B-Type:

```text
opcode[31:26] | rs1[25:22] | rs2[21:18] | offset[17:0]
```

**Alternatives.**

- *Use I-Type with `rd` as the second source register.* Fewer formats, but a
  hidden field reuse that is easy to misread and awkward in RTL.
- *Make branches compare against R0 only.* Too restrictive; breaks the
  required loop examples.
- *Use a 14-bit offset in R-Type.* Reduces branch range and still conflates
  register and offset fields.

**Consequences.** Three source-operand instructions remain impossible in v0.1
except for branches, which is acceptable for the required ISA. The decoder and
RTL have one extra explicit format.

## DD-002: Add LUI and expand large `LI` immediates in the assembler

**Context.** An I-Type instruction has only 18 immediate bits. The PRD requires
`LI` to load an immediate and defines 32-bit registers, but does not provide a
second instruction for the upper half of a 32-bit constant. Users reasonably
expect `LI R1, 0x11223344` to work.

**Decision.** Keep the ISA-level `LI` as a sign-extended 18-bit load and add
`LUI Rd, imm18` (`Rd = (imm & 0x3FFFF) << 14`). The assembler treats an
out-of-range `LI` source immediate as a pseudo-instruction and expands it to:

```asm
LUI Rd, upper18
ADDI Rd, Rd, lower14
```

The value is truncated to 32 bits; values outside the 32-bit range are
rejected. Label resolution counts expanded instructions.

**Alternatives.**

- *Require users to write `LUI` + `ADDI` manually.* Simple, but surprising for
  a basic `LI`.
- *Reserve two instruction words for `LI`.* Violates the fixed 32-bit
  instruction width.
- *Only support 18-bit constants.* Limits the machine unnecessarily and makes
  masks such as `0x80000000` hard to express.

**Consequences.** Most programs assemble one instruction per line. `LI` lines
with large constants consume two instruction slots, which is visible in
`gpu.program` and `step_count` and is documented in the ISA specification.

## DD-003: PC is an instruction index

**Context.** The PRD explicitly requires PC to count instructions rather than
bytes.

**Decision.** `pc` is an index into the loaded program list. Branch and jump
offsets are added directly to the index. Data memory remains byte-addressed.

**Consequences.** The simulator does not need an instruction-memory address
translation. A future RTL implementation can keep an instruction address
counter but must define the byte/word mapping consistently with this model.

## DD-004: HALT is permanent and updates PC

**Decision.** Executing `HALT` sets a `halted` flag and advances `PC` to
`PC + 1`. `run()` observes the flag and returns. Calling `step()` afterwards
raises `ExecutionHaltedError`; `run()` on a halted core returns 0.

**Rationale.** This gives a clear end state and avoids silently re-executing or
falling off the program. Advancing PC keeps the “PC points past the instruction
that was just executed” convention visible for debugging.

## DD-005: Strict 4-byte alignment for word accesses

**Decision.** `LOAD` and `STORE` require `address % 4 == 0` and the full word
inside `0 .. 0xFFFF`. Byte accesses (`read_u8`/`write_u8`) have no alignment
requirement. An effective address that is negative after adding a signed
offset is an error, not a 16-bit wrap.

**Alternatives.** Wrapping the address modulo 64 KiB is easy in hardware but
hides bugs and is not required by v0.1.

**Consequences.** Misaligned or out-of-range accesses fail loudly with typed
exceptions. Future RTL can choose to trap identically.

## DD-006: Signed division truncates toward zero

**Decision.** `DIV` interprets both operands as signed 32-bit integers,
divides, and truncates toward zero. `INT32_MIN / -1` wraps to `INT32_MIN`.
Division by zero raises `DivideByZeroError`.

**Rationale.** Truncation toward zero matches common integer hardware and the
expected result for tests such as `-7 / 2 == -3` (Python's `//` would give
`-4`). Wrapping the overflow case keeps the operation total modulo 2³².

## DD-007: Shift amounts use the low five bits

**Decision.** `SHL`, `SHR`, and `SAR` use `Rs2 & 31` as the shift amount.

**Rationale.** This is the natural 32-bit hardware behaviour and avoids Python
shift semantics that would otherwise produce values far outside the word
width.

## DD-008: R0 is hard-wired zero

**Decision.** Reads of `R0` return 0; writes are silently discarded. The
register file still stores 16 entries so indices map directly to hardware
registers.

**Consequences.** There is no trap on writing `R0`; it is a normal no-op.

## DD-009: Strict instruction validation

**Decision.** Unknown opcodes, reserved bits, unused non-zero fields,
out-of-range registers, and out-of-range immediates are rejected at
construction or decode time. The simulator does not mask away malformed fields.

**Rationale.** The simulator is a specification for hardware. Silent
normalisation would make illegal encodings appear valid and hide decoder bugs.

**Consequence.** `decode(encode(instruction)) == instruction` holds for every
canonical instruction because non-canonical instructions cannot be built.

## DD-010: Explicit exception taxonomy

**Decision.** Every failure mode has a dedicated exception inheriting from
`TinyGPUError` (with standard `ValueError` mixed in where appropriate).

**Rationale.** Tests and future tooling can distinguish an ALU fault from a
memory fault without parsing message strings. No broad `except` blocks hide
errors.

## DD-011: Facade owns the public API

**Decision.** `TinyGPU` in `gpu.py` wraps `Core`, `RegisterFile`, and `Memory`.
It parses register names and formats dumps but performs no instruction
execution itself. Advanced users can access `gpu.core` for debugging.

**Rationale.** The PRD asks that users not manipulate internal objects
directly, while keeping execution behaviour testable at the module level.

## DD-012: Functional, not cycle-accurate

**Decision.** v0.1 executes an instruction atomically. There are no pipeline
registers, stalls, caches, or clock cycles.

**Rationale.** The PRD explicitly scopes v0.1 to functional simulation. The ALU
is stateless and register/memory updates are explicit, so a cycle-accurate
implementation can later reuse the same architectural rules.

## DD-013: Loading a program preserves registers and memory

**Decision.** `load_program` validates and stores instructions, then resets PC,
halt state, trace, and step counter. It does **not** clear registers or memory.
`reset()` clears registers and memory; `restart()` only rewinds execution.

**Rationale.** Preloading data before loading a program is a common testing and
runtime pattern. Clearing everything on load would make that impossible and
would couple program loading to memory initialisation.

## DD-014: Memory is data memory only

**Decision.** The 64 KiB memory holds data. Instructions are loaded as a
separate `Instruction` list and are not fetched from data memory.

**Rationale.** v0.1 has no unified program/data address space requirement, and
a separate program representation makes the fetch/decode path explicit. A
future Harvard-style instruction memory can mirror this split directly in RTL.

## DD-015: Four fixed 32-bit lanes per vector register

**Decision.** v0.2 adds 16 vector registers of 128 bits, each viewed as four
32-bit lanes. Lane semantics reuse the scalar 32-bit ALU operations unchanged.

**Rationale.** Four 32-bit lanes are the smallest useful SIMD width that
matches the 32-bit scalar datapath, keeps the encoder unchanged (128 bits is
four words in memory), and is directly mappable to FPGA DSP/LUT structures.
The lane count is a named constant (`LANE_COUNT`) so later versions can widen
the datapath without touching instruction semantics.

## DD-016: Vector registers reuse the scalar instruction formats

**Decision.** Vector instructions reuse the existing R/I/M formats and opcodes
`0x16`–`0x27`. The opcode alone determines whether an encoded register field
names a scalar or vector register.

**Rationale.** Adding a new format would duplicate decode logic for no gain;
all vector operations need at most two source registers, one destination, and
(for lanes and offsets) one small immediate. A separate opcode range keeps the
scalar ISA bit-for-bit compatible with v0.1.

## DD-017: `V0` is not a zero register

**Decision.** All 16 vector registers are writable. Only scalar `R0` is
hard-wired to zero.

**Rationale.** A zero vector register is rarely useful, and reserving `V0`
would reduce the already small register file. Programs that need zeros can use
`VLI Vd, 0`.

## DD-018: `VEXTRACT`/`VINSERT` use the `rs2` field as the lane index

**Decision.** The lane selector is a 2-bit field carried in `rs2`. The decoder
and the `Instruction` constructor reject lane values outside `0..3`; the
assembler rejects them with a source line.

**Rationale.** Two bits are enough for four lanes, and reusing `rs2` avoids a
new format. Validating at construction time keeps malformed instructions from
ever entering the program list.

## DD-019: 128-bit vector accesses must be 16-byte aligned

**Decision.** `VLOAD`/`VSTORE` require `address % 16 == 0` and the full 16
bytes must fit inside the 64 KiB memory. Each transfer is logged as four
consecutive 32-bit memory accesses.

**Rationale.** Alignment is a hard requirement for the future RTL memory
interface, and it makes lane ordering unambiguous. Logging per 32-bit word
keeps the existing `MemoryAccess` record unchanged and lets tests observe
exactly the words that moved.

## DD-020: No vector reductions, compares, or branches in v0.2

**Decision.** v0.2 provides element-wise arithmetic, logic, shifts, lane
movement, and load/store only. Reductions and vector control flow are deferred.

**Rationale.** The PRD roadmap scopes v0.2 to SIMD execution. Deferring these
keeps the ISA surface small and avoids committing to a mask/predication model
before later scheduling and control-flow work clarifies it. `VEXTRACT` plus scalar
instructions can express reductions today.

## DD-021: Multi-core machine with an SPMD program model

**Decision.** v0.3 introduces `Machine`, which owns a configurable number of
`Core` instances (default 4). Every core runs the same instruction list with
private scalar/vector registers and PC, and all cores share one data memory.

**Rationale.** SPMD is the simplest parallel execution model that still
matches GPU practice, and it keeps kernel loading unchanged: one program, many
execution units. Private register files are the natural mapping to per-core
RTL state. A configurable core count lets tests exercise 1, 2, and N cores
without changing the ISA.

## DD-022: Deterministic one-instruction-per-core scheduler

**Decision.** `Machine.step()` executes one scheduler cycle in which every
runnable core executes exactly one instruction, in ascending core-id order.
Halted cores and cores waiting at a barrier are skipped. The scheduler is
functional, not cycle-accurate.

**Rationale.** A deterministic interleaving makes multi-core programs and
their traces reproducible, which is required for reliable tests and debugging.
Ascending issue order gives a simple, documented memory ordering rule. The
model leaves room for a later cycle-accurate scheduler without changing
architectural semantics.

## DD-023: Core identity through read-only `CSRR` registers

**Decision.** Add one I-Type instruction, `CSRR Rd, CSR`, with read-only
selectors `CORE_ID` (0) and `CORE_COUNT` (1). The selector occupies the
immediate field, and `rs1` must be zero. The assembler accepts symbolic names.

**Rationale.** SPMD programs need to partition work by core. Special-casing
two separate opcodes would waste encoding space and force a new format; a
small CSR space is extensible for future status registers (for example cycle
counters) and keeps the instruction format unchanged. Read-only access avoids
committing to a writable control-register model in v0.3.

## DD-024: Barrier semantics count halted cores as arrived

**Decision.** `BAR` is an N-Type instruction. A waiting core keeps its PC on
the barrier. The scheduler releases all waiting cores when every non-halted
core is waiting; halted cores are treated as arrived. Single-core execution
treats `BAR` as a no-op.

**Rationale.** Counting halted cores as arrived prevents a late-exiting core
from deadlocking survivors at a barrier, which is the common bulk-synchronous
pattern. Keeping the PC on `BAR` makes the wait state explicit and observable.
A single-core no-op keeps `Core` usable as a standalone v0.2-compatible
execution unit.

## DD-025: Shared memory without caches or atomics

**Decision.** All cores share one `Memory` object. Within a scheduler cycle,
reads observe writes from lower-id cores in the same cycle. v0.3 provides no
caches, coherence protocol, atomic operations, or fences; `BAR` is the only
cross-core ordering primitive.

**Rationale.** The PRD scopes v0.3 to multiple execution units and a parallel
scheduling model. A shared-memory functional model is sufficient to run SPMD
kernels and to define deterministic results, while avoiding a premature
consistency model. Cache and atomic semantics belong with the cycle-accurate
and RTL work, where their cost can be evaluated.
