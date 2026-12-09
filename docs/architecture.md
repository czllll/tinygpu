# TinyGPU v0.1 Architecture

TinyGPU is a custom single-core GPGPU architecture. v0.1 is a **functional
simulator**: it executes the ISA in program order and produces architecturally
correct state, without modelling clock cycles or real FPGA timing.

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
|          |      |     ALU     |           | Memory unit | |
|          |      +-------------+           +-------------+ |
|          |             |                         |       |
|          |             v                         v       |
|          |      +-------------+           +-------------+ |
|          |      | Register    | <-------- |  64 KiB     | |
|          |      | File 16x32  |           |  memory     | |
|          |      +-------------+           +-------------+ |
|          |                          |                    |
|          +--------------------------+ next PC            |
+----------------------------------------------------------+
                           |
                           v
                    TinyGPU facade API
       (registers, memory, trace, dumps, run/step/reset)
```

## 2. Module responsibilities

| Module | Responsibility |
| --- | --- |
| `alu.py` | Pure 32-bit combinational operations; no state |
| `registers.py` | 16×32-bit register state; R0 hard-wired zero |
| `memory.py` | 64 KiB byte-addressable little-endian memory and access checks |
| `instruction.py` | Opcode enum, instruction formats, encoding/decoding, validation |
| `assembler.py` | Two-pass text-to-`Instruction` translation |
| `core.py` | PC, fetch/decode/execute loop, branches, HALT, trace logs |
| `gpu.py` | Public `TinyGPU` facade; no duplicated execution logic |
| `exceptions.py` | Explicit error taxonomy |

## 3. Execution model

One instruction per `step()`:

1. **Fetch** — read `program[PC]`. If `PC` is outside the program, raise
   `ProgramCounterError`.
2. **Decode** — instructions are validated `Instruction` objects. Encoded
   words are decoded at load time.
3. **Execute** — read source registers, call the ALU or memory subsystem,
   write the destination register or memory word, and compute `next_pc`.
4. **Commit** — update the register file, memory, and PC. HALT sets
   `halted = True`.

`run(max_steps)` repeats `step()` until HALT. The step budget prevents
infinite loops and raises `MaxStepsExceededError`.

State transitions:

```text
EMPTY --load_program--> READY --step/run--> RUNNING --HALT--> HALTED
                          ^                    |
                          +----restart---------+
```

`reset()` clears registers and memory and rewinds the PC. `restart()` rewinds
only the execution state. Loading a program preserves registers and memory so
data can be preloaded before execution.

## 4. Core state

| State | Meaning |
| --- | --- |
| `program` | Immutable sequence of validated instructions |
| `pc` | Current instruction index |
| `halted` | HALT has executed |
| `step_count` | Instructions executed since the last restart |
| `current_instruction` | Last fetched instruction |
| `trace` | `TraceEntry(pc, instruction)` for every step |
| `memory_log` | `MemoryAccess(pc, kind, address, value)` for every successful access |

The trace is intentionally append-only until `restart()` or `reset()`, which
makes debugging and test assertions straightforward.

## 5. Data widths and invariants

- Every register value and ALU result is masked to 32 bits.
- Register indices are validated at every read and write.
- Memory addresses are validated to 16 bits before use.
- 32-bit memory accesses require `address % 4 == 0`.
- Immediate and offset fields are 18-bit signed.
- PC is an instruction index; byte addressing applies only to data memory.
- The decoder rejects unknown opcodes and non-zero reserved bits.

## 6. Extensibility

The v0.1 layout deliberately leaves room for the roadmap:

- **v0.2 SIMD**: add vector registers and a vector ALU alongside the scalar
  register file; keep the instruction decoder table-driven.
- **v0.3 scheduling**: wrap `Core` in a block/warp scheduler and replicate the
  register file per lane.
- **v0.4 matrix engine**: add a new M-Type-like memory/operand format and an
  accelerator unit with its own state.
- **v0.5 cycle accuracy**: replace the direct `step()` execution with staged
  pipeline state while preserving the same architectural results.
- **v0.6 RTL**: map each Python module to a SystemVerilog module with matching
  port widths and state transitions.

No module in v0.1 assumes that execution must be instantaneous; the pure ALU
and explicit register/memory state already separate combinational logic from
state updates.
