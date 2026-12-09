# TinyGPU v0.3 Architecture

TinyGPU is a custom multi-core GPGPU architecture. v0.3 is a **functional
simulator**: several execution units run the same SPMD program, share one
memory, and synchronize with barriers. It produces architecturally correct
state under a deterministic interleaving, without modelling clock cycles or
real FPGA timing.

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
+-------------------------------------------------------------+
|                          Machine                            |
|                                                             |
|  +-------------------------------------------------------+  |
|  | Scheduler: one instruction per runnable core / cycle   |  |
|  | issue order: core 0, core 1, ... ; barrier release      |  |
|  +---------------------------+---------------------------+  |
|                              |                              |
|      +-----------------------+----------------------+       |
|      v                       v                      v       |
|  +---------+            +---------+            +---------+  |
|  | Core 0  |            | Core 1  |    ...     | Core N  |  |
|  | PC/ALU  |            | PC/ALU  |            | PC/ALU  |  |
|  | R + V   |            | R + V   |            | R + V   |  |
|  +----+----+            +----+----+            +----+----+  |
|       |                      |                      |       |
|       +----------------------+----------------------+       |
|                              v                              |
|                   +---------------------+                   |
|                   | Shared memory 64 KiB|                   |
|                   +---------------------+                   |
+-------------------------------------------------------------+
                           |
                           v
            Machine API / single-core TinyGPU API
     (cores, registers, vectors, memory, trace, dumps, run/step/reset)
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
| `core.py` | One execution unit: PC, fetch/decode/execute, scalar/vector ops, `CSRR`, `BAR`, HALT, trace logs |
| `machine.py` | Multi-core machine: shared memory, SPMD loading, deterministic scheduler, barriers, machine-wide trace |
| `gpu.py` | Public single-core `TinyGPU` facade; no duplicated execution logic |
| `exceptions.py` | Explicit error taxonomy |

## 3. Execution model

### Single core

One instruction per `Core.step()`:

1. **Fetch** — read `program[PC]`. If `PC` is outside the program, raise
   `ProgramCounterError`.
2. **Decode** — instructions are validated `Instruction` objects. Encoded
   words are decoded at load time.
3. **Execute** — read scalar/vector source registers, call the scalar ALU,
   vector ALU, or memory subsystem, write the destination register or memory
   word, and compute `next_pc`.
4. **Commit** — update the scalar/vector register files, memory, and PC. HALT
   sets `halted = True`.

`Core.run(max_steps)` repeats `step()` until HALT. The step budget prevents
infinite loops and raises `MaxStepsExceededError`.

### Multi-core scheduling

One `Machine.step()` is one scheduler cycle:

1. For every core in ascending id order: if it is halted or waiting at `BAR`,
   skip it; otherwise execute exactly one instruction.
2. Record a `MachineTraceEntry(cycle, core_id, pc, instruction)` for every
   issued instruction and copy new memory accesses into the machine-wide log.
3. If every non-halted core is waiting at `BAR`, release all of them (advance
   their PCs past the barrier).
4. Increment the cycle counter.

All cores run the same program (SPMD). A core that halts early is skipped;
remaining cores continue until every core has halted. The schedule is
deterministic, so tests and debug traces are reproducible. The model is
functional: instruction latencies, stalls, and cache effects are ignored.

`Machine.run(max_cycles)` repeats `step()` until every core halts and raises
`MaxStepsExceededError` if the cycle budget is exhausted.

State transitions:

```text
EMPTY --load_program--> READY --step/run--> RUNNING --HALT--> HALTED
                          ^                    |
                          +----restart---------+
```

`Machine.reset()` clears all cores and the shared memory and rewinds every PC.
`Machine.restart()` rewinds every core while preserving architectural state.
Loading a program preserves registers, vectors, and memory so data can be
preloaded before execution.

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

Machine state:

| State | Meaning |
| --- | --- |
| `cores` | Configurable list of execution units |
| `memory` | One memory shared by every core |
| `cycles` | Scheduler cycles executed since the last restart |
| `trace` | `MachineTraceEntry(cycle, core_id, pc, instruction)` |
| `memory_log` | `MachineMemoryAccess(cycle, core_id, pc, kind, address, value)` |

Each core additionally has `core_id`, `core_count`, and `barrier_waiting`.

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
- `CSRR` exposes only read-only `CORE_ID` and `CORE_COUNT`; any other selector
  is rejected at construction and decode time.
- Every core has private scalar/vector registers and a private PC, but all
  cores share one `Memory` object.
- A core waiting at `BAR` cannot be stepped directly; the scheduler releases
  it once every non-halted core has arrived.

## 6. Extensibility

The v0.3 layout deliberately leaves room for the roadmap:

- **v0.4 matrix engine**: add a new M-Type-like memory/operand format and an
  accelerator unit with its own state. The scheduler can issue it as another
  execution unit.
- **v0.5 cycle accuracy**: replace the direct `step()` execution with staged
  pipeline state while preserving the same architectural results.
- **v0.6 RTL**: map each Python module to a SystemVerilog module with matching
  port widths and state transitions.

No module in v0.3 assumes that execution must be instantaneous; the pure ALU,
explicit register/memory state, and one-instruction-per-core scheduler already
separate combinational logic from state updates.
