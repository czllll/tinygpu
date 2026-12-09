# TinyGPU v0.3

TinyGPU is a from-scratch GPGPU project with its own ISA, execution model,
register file, memory subsystem, assembler, and runtime API. **v0.3 is a
software functional simulator written in Python** that executes TinyGPU
assembly instruction by instruction.

v0.1 established the scalar machine. v0.2 added a 4-lane SIMD vector unit.
v0.3 adds multiple execution units, one shared memory, and a deterministic
parallel scheduler with barriers, while keeping every earlier program
compatible.

The goal is not a matrix-multiplication demo: the simulator establishes the
architectural contract that later versions will implement in SystemVerilog and
FPGA hardware, and eventually use to run Transformer inference.

## Features

- Custom 32-bit fixed-width ISA with R/I/M/B/N instruction formats.
- 16 × 32-bit scalar registers, with `R0` hard-wired to zero.
- v0.2 SIMD: 16 × 128-bit vector registers, four 32-bit lanes each.
- Vector arithmetic, logic, shifts, broadcasts, lane extract/insert, and
  128-bit vector loads/stores.
- 64 KiB byte-addressable little-endian memory with alignment checks.
- 32-bit scalar ALU plus lane-wise vector ALU operations.
- Sequential fetch → decode → execute core with PC, branches, HALT.
- Two-pass assembler with labels, comments, decimal/hex immediates, scalar and
  vector register syntax.
- Structured `Instruction` objects and round-trip binary encoding/decoding.
- v0.3 multi-core `Machine` with a configurable number of execution units,
  shared 64 KiB memory, and SPMD program loading.
- Deterministic parallel scheduler: one instruction per runnable core per
  cycle, with `BAR` synchronization and `CSRR` core-id/core-count access.
- Public `TinyGPU` (single-core) and `Machine` (multi-core) facades, execution
  traces, memory access logs, and dumps.
- 238 automated pytest tests covering every module and complete scalar, SIMD,
  and multi-core programs.

## Architecture

```text
                 TinyGPU Program (assembly / Instruction list)
                                   |
                                   v
                          +----------------+
                          |   Assembler    |
                          +----------------+
                                   |
                                   v
+---------------------------------------------------------------+
|                           Machine                             |
|                                                               |
|        +---------------- Scheduler (per-cycle issue) ----------+   |
|        |                                                   |   |
|   +----v----+     +---------+     +---------+     +------+ |   |
|   | Core 0  |     | Core 1  |     | Core 2  | ... |Core N| |   |
|   | PC, ALU |     | PC, ALU |     | PC, ALU |     |      | |   |
|   | R/V regs|     | R/V regs|     | R/V regs|     |      | |   |
|   +----+----+     +----+----+     +----+----+     +--+---+ |   |
|        |               |               |             |     |   |
|        +---------------+---------------+-------------+     |   |
|                                |                           |   |
|                                v                           |   |
|                     Shared Memory (64 KiB)                 |   |
+---------------------------------------------------------------+
                                   |
                                   v
                    Machine API / single-core TinyGPU API
```

See [`docs/architecture.md`](docs/architecture.md) for module boundaries and
extensibility notes.

## Requirements

- Python 3.12 or newer
- macOS on Apple Silicon (also runs on any Python 3.12+ platform)
- `pytest` and `ruff` for development

No runtime third-party dependencies.

## Installation

```bash
cd tinygpu

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Or with `uv`:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

If you only want to run from the repository without installing, pytest is
configured with `pythonpath = ["simulator"]`; the example runner also adds the
package path automatically.

## Quick start

```python
from tinygpu import TinyGPU

gpu = TinyGPU()

program = """
LI R1, 10
LI R2, 20
ADD R3, R1, R2
HALT
"""

gpu.load_assembly(program)
gpu.run()

print(gpu.read_register("R3"))  # 30
```

Output:

```text
30
```

### Step-by-step execution

```python
gpu = TinyGPU()
gpu.load_assembly("LI R1, 1\nADDI R1, R1, 1\nHALT")

gpu.step()
print(gpu.pc, gpu.read_register("R1"))  # 1 1
gpu.step()
print(gpu.pc, gpu.read_register("R1"))  # 2 2
gpu.step()
print(gpu.halted)  # True
```

### SIMD example

```python
gpu = TinyGPU()
gpu.load_assembly("""
VLI V1, 10
VLI V2, 20
VADD V3, V1, V2
VSTORE V3, [R0]
VEXTRACT R1, V3, 0
HALT
""")
gpu.run()
print(gpu.read_vector("V3"))  # (30, 30, 30, 30)
print(gpu.read_register("R1"))  # 30
```

Vector memory instructions are 128-bit (four words) and require 16-byte
alignment. See [`docs/simd.md`](docs/simd.md) for the full SIMD specification.

### Multi-core example

```python
from tinygpu import Machine

machine = Machine(core_count=4)
machine.load_assembly("""
CSRR R1, CORE_ID
LI R2, 16
MUL R3, R1, R2
VBCAST V1, R1
VSTORE V1, [R3]
HALT
""")
machine.run()

for core_id in range(4):
    print(core_id, machine.read_vector(core_id, "V1"), machine.read_memory(core_id * 16))
```

Every core runs the same program (SPMD) but has private scalar/vector
registers. `CSRR` reads `CORE_ID` or `CORE_COUNT`; `BAR` synchronizes all
non-halted cores. Scheduling is deterministic and documented in
[`docs/scheduling.md`](docs/scheduling.md).

### Debug trace

```python
gpu.run(debug=True)
```

```text
[0000] LI R1, 10
[0001] LI R2, 20
[0002] ADD R3, R1, R2
[0003] HALT

Execution completed.
Steps: 4

Registers:
R1 = 10
R2 = 20
R3 = 30
```

### Public API

```python
gpu.load_assembly(source)  # assemble and load text
gpu.load_assembly_file(path)  # load a .asm file
gpu.load_program(instructions)  # list[Instruction]
gpu.load_words(words)  # list[int] encoded words

gpu.step()  # execute one instruction
gpu.run(max_steps=10000)  # run until HALT
gpu.run(debug=True)  # print trace and state

gpu.read_register("R1")
gpu.write_register("R1", 100)

gpu.read_vector("V1")  # (lane0, lane1, lane2, lane3)
gpu.read_vector_lane("V1", 2)
gpu.write_vector("V1", [1, 2, 3, 4])
gpu.write_vector("V1", 7)  # broadcast to all lanes
gpu.write_vector_lane("V1", 2, 99)

gpu.read_memory(address)  # 32-bit read by default
gpu.write_memory(address, value)
gpu.read_memory(address, size=1)  # byte read
gpu.write_memory(address, value, size=1)
gpu.read_memory_bytes(address, length)
gpu.write_memory_bytes(address, data)

gpu.dump_registers(nonzero_only=True)
gpu.dump_vectors(nonzero_only=True)
gpu.dump_memory(start=0, length=64)
gpu.dump_trace()
gpu.dump_state()

gpu.reset()  # clear registers, vectors, and memory; keep program
gpu.reset(clear_program=True)
gpu.restart()  # rewind PC, keep registers/vectors/memory/program
```

Multi-core `Machine` API:

```python
machine = Machine(core_count=4, max_cycles=10000)
machine.load_assembly(source)  # SPMD: same program in every core
machine.load_assembly_file(path)
machine.load_program(instructions)  # Instruction objects or encoded words

machine.run(max_cycles=10000)  # one scheduler call
machine.run(debug=True)
machine.step()  # one machine cycle, returns issue count

machine.read_register(0, "R1")  # core id, register
machine.write_register(0, "R1", 10)
machine.read_vector(0, "V1")
machine.read_vector_lane(0, "V1", 2)
machine.write_vector(0, "V1", [1, 2, 3, 4])
machine.write_vector(0, "V1", 7)  # broadcast
machine.write_vector_lane(0, "V1", 2, 99)

machine.read_memory(address)
machine.write_memory(address, value)
machine.read_memory_bytes(address, length)
machine.write_memory_bytes(address, data)

machine.dump_registers(0, nonzero_only=True)
machine.dump_vectors(0, nonzero_only=True)
machine.dump_trace()
machine.dump_state()

machine.reset()  # clear all cores and shared memory
machine.restart()  # rewind all cores, keep state
```

## Instruction set

| Category | Instructions |
| --- | --- |
| Data movement | `MOV`, `LI`, `LUI` |
| Arithmetic | `ADD`, `SUB`, `MUL`, `DIV`, `ADDI` |
| Logic | `AND`, `OR`, `XOR`, `NOT`, `SHL`, `SHR`, `SAR` |
| Memory | `LOAD`, `STORE` |
| Control flow | `JMP`, `BEQ`, `BNE`, `HALT` |
| SIMD movement | `VMOV`, `VLI`, `VBCAST`, `VEXTRACT`, `VINSERT` |
| SIMD arithmetic | `VADD`, `VSUB`, `VMUL`, `VDIV` |
| SIMD logic | `VAND`, `VOR`, `VXOR`, `VNOT`, `VSHL`, `VSHR`, `VSAR` |
| SIMD memory | `VLOAD`, `VSTORE` |
| Multi-core control | `CSRR`, `BAR` |

Instruction word layout:

```text
R-Type  opcode[31:26] rd[25:22] rs1[21:18] rs2[17:14] reserved[13:0]
I-Type  opcode[31:26] rd[25:22] rs1[21:18] imm[17:0]
M-Type  opcode[31:26] rd[25:22] base[21:18] offset[17:0]
B-Type  opcode[31:26] rs1[25:22] rs2[21:18] offset[17:0]
N-Type  opcode[31:26] reserved[25:0]
```

Full specification: [`docs/isa.md`](docs/isa.md).
SIMD specification: [`docs/simd.md`](docs/simd.md).
Scheduling model: [`docs/scheduling.md`](docs/scheduling.md).
Per-instruction details: [`docs/instruction_reference.md`](docs/instruction_reference.md).

Notes:

- Immediates and offsets are 18-bit signed values.
- PC is an instruction index; branch offsets are relative to the next
  instruction.
- `LOAD`/`STORE` support aligned 32-bit accesses only.
- `VLOAD`/`VSTORE` transfer four words (128 bits) and require 16-byte
  alignment.
- `LI` values outside 18 signed bits are expanded by the assembler into
  `LUI` + `ADDI`, so any 32-bit constant can be loaded.
- Vector register `V0` is an ordinary register; only scalar `R0` is
  hard-wired to zero.
- `CSRR Rd, CORE_ID` and `CSRR Rd, CORE_COUNT` expose the execution unit's
  index and the machine configuration.
- `BAR` waits until every non-halted core reaches a barrier.

## Example programs

`examples/` contains runnable assembly:

| File | Result |
| --- | --- |
| `hello_gpu.asm` | `R1 = 42`, `R2 = 42` |
| `arithmetic.asm` | `R3 = 30`, `R4 = 600` |
| `loop.asm` | `R1 = 5050` (sum 1…100) |
| `memory.asm` | `R6 = 66` (store/load 11, 22, 33) |
| `simd.asm` | `V4 = [600 × 4]`, `R6 = 2400` |
| `multicore.asm` | core *i* writes `100 + i` to address `i × 16` |
| `barrier.asm` | fast cores read `0xAA` only after core 0 writes it |

Run one from the command line:

```bash
python scripts/run_example.py examples/arithmetic.asm
python scripts/run_example.py examples/loop.asm --debug
python scripts/run_example.py examples/simd.asm
python scripts/run_multicore.py
python scripts/run_multicore.py examples/barrier.asm --cores 2 --debug
```

Example: loop sum

```asm
LI R1, 0
LI R2, 0
LI R3, 100
loop:
ADDI R2, R2, 1
ADD R1, R1, R2
BNE R2, R3, loop
HALT
```

## Testing

```bash
pytest
```

Current result:

```text
238 passed
```

The suite covers the ALU, scalar and vector register files, memory, instruction
encoding and decoding, assembler, core behaviour, machine scheduling, barriers,
and end-to-end scalar, SIMD, and multi-core programs. All results are produced
by executing TinyGPU instructions; no test bypasses the core by computing an
expected answer in Python.

Lint and format:

```bash
ruff check .
ruff format --check .
```

## Project structure

```text
tinygpu/
├── README.md
├── LICENSE
├── pyproject.toml
├── .gitignore
├── docs/
│   ├── architecture.md
│   ├── isa.md
│   ├── simd.md
│   ├── scheduling.md
│   ├── instruction_reference.md
│   └── design_decisions.md
├── simulator/
│   └── tinygpu/
│       ├── __init__.py
│       ├── gpu.py
│       ├── alu.py
│       ├── registers.py
│       ├── vector.py
│       ├── memory.py
│       ├── instruction.py
│       ├── assembler.py
│       ├── core.py
│       ├── machine.py
│       └── exceptions.py
├── tests/
│   ├── test_alu.py
│   ├── test_registers.py
│   ├── test_vector.py
│   ├── test_memory.py
│   ├── test_instruction.py
│   ├── test_assembler.py
│   ├── test_core.py
│   ├── test_machine.py
│   └── test_integration.py
├── examples/
│   ├── hello_gpu.asm
│   ├── arithmetic.asm
│   ├── loop.asm
│   ├── memory.asm
│   ├── simd.asm
│   ├── multicore.asm
│   └── barrier.asm
└── scripts/
    ├── run_example.py
    └── run_multicore.py
```

## Current limitations (v0.3)

- Multiple cores share one 64 KiB memory but there is no cache, coherence
  protocol, or atomic instruction. Concurrent writes to the same address are
  resolved deterministically by scheduler order, not by a hardware memory
  model.
- The scheduler is functional, not timing-accurate: one instruction per
  runnable core per cycle, no stalls, pipelines, or latency modelling.
- All cores run the same program (SPMD). There are no independent kernels,
  preemption, or work queues.
- SIMD has four lanes per core but no warp-level SIMT, divergence masks, or
  per-lane scheduling.
- `BAR` is the only inter-core synchronization primitive; there are no fences,
  atomics, or semaphores.
- No matrix engine, Tensor Core, or floating point (FP16/BF16/FP8).
- No instruction memory: programs are loaded as Python objects.
- No CUDA compatibility, PyTorch backend, SGLang integration, or Transformer
  execution.
- No SystemVerilog RTL, FPGA bitstream, DDR controller, or PCIe driver.
- Data memory is 64 KiB; scalar accesses are aligned 32-bit, vector accesses
  are aligned 128-bit.
- SIMD has no vector compare/branch or horizontal reduction instructions;
  scalar control flow and `VEXTRACT` handle those cases.

These are intentionally out of scope for v0.3. See
[`docs/design_decisions.md`](docs/design_decisions.md) for every architectural
choice and the alternatives considered.

## Roadmap

| Version | Goal |
| --- | --- |
| v0.1 | Single-core functional simulator |
| v0.2 | SIMD / vector execution (implemented) |
| v0.3 | Multiple execution units and parallel scheduling (implemented) |
| v0.4 | Matrix compute engine |
| v0.5 | Cycle-accurate simulator |
| v0.6 | SystemVerilog implementation of the base hardware |
| v0.7 | Verilator RTL verification |
| v0.8 | FPGA synthesis and deployment |
| v0.9 | Runtime and kernel library |
| v1.0 | Run a small Transformer model |

## License

MIT.
