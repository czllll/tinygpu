# TinyGPU v0.2 Architecture

TinyGPU is a custom single-core GPGPU architecture. v0.2 is a **functional
simulator**: it executes the scalar ISA and the SIMD vector extension in
program order and produces architecturally correct state, without modelling
clock cycles or real FPGA timing.

The Python implementation is a behavioural specification for the eventual
SystemVerilog RTL, so each module has a narrow interface and explicit state.

## 1. Block diagram

```text
                 TinyGPU assembly source
                           |
                           v
                   +---------------+
                   |   Assembler   |  two passes, labels, pseudo-LI
                   +---------------+
                           |
                           v
                   list[Instruction] / 32-bit words
                           |
                           v
+----------------------------------------------------------+
|                         Core                             |
|                                                          |
|  +----------------+      +----------------------------+  |
|  | Program Counter| ---> | Fetch: program[PC]         |  |
|  +----------------+      +----------------------------+  |
|          ^                          |                    |
|          |                          v                    |
|          |               +----------------------------+  |
|          |               | Decode / control            |  |
|          |               +----------------------------+  |
|          |                          |                    |
|          |             +------------+------------+       |
|          |             v                         v       |
|          |      +-------------+           +-------------+ |
|          |      |  Scalar ALU |           | Vector ALU  | |
|          |      |             |           | 4 x 32-bit  | |
|          |      +-------------+           +-------------+ |
|          |             |                         |       |
|          |             v                         v       |
|          |      +-------------+           +-------------+ |
|          |      | Register    |           | Vector File | |
|          |      | File 16x32  |           | 16 x 128    | |
|          |      +-------------+           +-------------+ |
|          |             |                         |       |
|          |             +------------+------------+       |
|          |                          v                    |
|          |                  +-------------+              |
|          |                  | Memory unit |              |
|          |                  |  64 KiB     |              |
|          |                  +-------------+              |
|          |                          |                    |
|          +--------------------------+ next PC            |
+----------------------------------------------------------+
                           |
                           v
                    TinyGPU facade API
     (scalar/vector registers, memory, trace, dumps, run/step/reset)
```

## 2. Module responsibilities

| Module | Responsibility |
| --- | --- |
| `alu.py` | Pure 32-bit combinational operations; no state |
| `registers.py` | 16×32-bit scalar register state; R0 hard-wired zero |
| `vector.py` | 16×128-bit vector register state, four 32-bit lanes each |
| `memory.py` | 64 KiB byte-addressable little-endian memory; 32-bit and 128-bit access checks |
| `instruction.py` | Opcode enum, instruction formats, encoding/decoding, validation |
| `assembler.py` | Two-pass text-to-`Instruction` translation, scalar and vector syntax |
| `core.py` | PC, fetch/decode/execute loop, scalar/vector execution, branches, HALT, trace logs |
| `gpu.py` | Public `TinyGPU` facade; no duplicated execution logic |
| `exceptions.py` | Explicit error taxonomy |

## 3. Execution model

One instruction per `step()`:

1. **Fetch** — read `program[PC]`. If `PC` is outside the program, raise
   `ProgramCounterError`.
2. **Decode** — instructions are validated `Instruction` objects. Encoded
   words are decoded at load time.
3. **Execute** — read scalar/vector source registers, call the scalar ALU,
   vector ALU, or memory subsystem, write the destination register or memory
   word, and compute `next_pc`.
4. **Commit** — update the scalar/vector register files, memory, and PC. HALT
   sets `halted = True`.

`run(max_steps)` repeats `step()` until HALT. The step budget prevents
infinite loops and raises `MaxStepsExceededError`.

State transitions:

```text
EMPTY --load_program--> READY --step/run--> RUNNING --HALT--> HALTED
                          ^                    |
                          +----restart---------+
```

`reset()` clears scalar registers, vector registers, and memory and rewinds the
PC. `restart()` rewinds only the execution state. Loading a program preserves
registers, vectors, and memory so data can be preloaded before execution.

## 4. Core state

| State | Meaning |
| --- | --- |
| `program` | Immutable sequence of validated instructions |
| `pc` | Current instruction index |
| `halted` | HALT has executed |
| `step_count` | Instructions executed since the last restart |
| `current_instruction` | Last fetched instruction |
| `registers` | 16 scalar 32-bit registers |
| `vectors` | 16 vector registers, each four 32-bit lanes |
| `trace` | `TraceEntry(pc, instruction)` for every step |
| `memory_log` | `MemoryAccess(pc, kind, address, value)` per successful 32-bit access |

Vector loads/stores append four consecutive `MemoryAccess` entries, one per
32-bit word. The trace is intentionally append-only until `restart()` or
`reset()`, which makes debugging and test assertions straightforward.

## 5. Data widths and invariants

- Every scalar register value and scalar ALU result is masked to 32 bits.
- Every vector lane is an independent 32-bit value.
- Scalar register indices and vector register indices are validated at every
  read and write.
- `VEXTRACT`/`VINSERT` lane indices are validated to `0..3`.
- Memory addresses are validated to 16 bits before use.
- 32-bit memory accesses require `address % 4 == 0`.
- 128-bit vector accesses require `address % 16 == 0`.
- Immediate and offset fields are 18-bit signed.
- PC is an instruction index; byte addressing applies only to data memory.
- The decoder rejects unknown opcodes, non-zero reserved bits, and invalid
  lane fields.
- `V0` is an ordinary vector register; only `R0` is hard-wired zero.

## 6. Extensibility

The v0.2 layout deliberately leaves room for the roadmap:

- **v0.3 scheduling**: wrap `Core` in a block/warp scheduler and replicate the
  scalar/vector register files per lane.
- **v0.4 matrix engine**: add a new M-Type-like memory/operand format and an
  accelerator unit with its own state.
- **v0.5 cycle accuracy**: replace the direct `step()` execution with staged
  pipeline state while preserving the same architectural results.
- **v0.6 RTL**: map each Python module to a SystemVerilog module with matching
  port widths and state transitions.

No module in v0.2 assumes that execution must be instantaneous; the pure ALU
and explicit register/memory state already separate combinational logic from
state updates.
