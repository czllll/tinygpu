# TinyGPU v0.2

TinyGPU is a from-scratch GPGPU project with its own ISA, execution model,
register file, memory subsystem, assembler, and runtime API. **v0.2 is a
software functional simulator written in Python** that executes TinyGPU
assembly instruction by instruction.

v0.1 established the scalar machine. v0.2 adds a 4-lane SIMD vector unit while
keeping the scalar ISA and v0.1 programs fully compatible.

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
- Public `TinyGPU` facade, execution trace, memory access log, and dumps.
- 189 automated pytest tests covering every module and complete scalar/SIMD
  programs.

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
+-------------------------------------------------------------+
|                           Core                              |
|                                                             |
|   Program Counter --> Fetch --> Decode --> Control Unit     |
|                                             |       |       |
|                                             v       v       |
|                                          ALU    Vector ALU  |
|                                             |       |       |
|                                             v       v       |
|                                      Register File  Vector  |
|                                        (16 x 32)    File    |
|                                             |      (16x128)|
|                                             +--> Memory (64 KiB)
+-------------------------------------------------------------+
                                   |
                                   v
                         TinyGPU facade / Python API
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

## Example programs

`examples/` contains runnable assembly:

| File | Result |
| --- | --- |
| `hello_gpu.asm` | `R1 = 42`, `R2 = 42` |
| `arithmetic.asm` | `R3 = 30`, `R4 = 600` |
| `loop.asm` | `R1 = 5050` (sum 1…100) |
| `memory.asm` | `R6 = 66` (store/load 11, 22, 33) |
| `simd.asm` | `V4 = [600 × 4]`, `R6 = 2400` |

Run one from the command line:

```bash
python scripts/run_example.py examples/arithmetic.asm
python scripts/run_example.py examples/loop.asm --debug
python scripts/run_example.py examples/simd.asm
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
189 passed
```

The suite covers the ALU, scalar and vector register files, memory, instruction
encoding and decoding, assembler, core behaviour, and end-to-end scalar and
SIMD programs. All results are produced by executing TinyGPU instructions; no
test bypasses the core by computing an expected answer in Python.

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
│       └── exceptions.py
├── tests/
│   ├── test_alu.py
│   ├── test_registers.py
│   ├── test_vector.py
│   ├── test_memory.py
│   ├── test_instruction.py
│   ├── test_assembler.py
│   ├── test_core.py
│   └── test_integration.py
├── examples/
│   ├── hello_gpu.asm
│   ├── arithmetic.asm
│   ├── loop.asm
│   ├── memory.asm
│   └── simd.asm
└── scripts/
    └── run_example.py
```

## Current limitations (v0.2)

- One execution core; SIMD has four lanes but there are no warps, lanes per
  thread, or hardware scheduling.
- No matrix engine, Tensor Core, or floating point (FP16/BF16/FP8).
- No caches, pipelining, cycle-accurate timing, or performance model.
- No instruction memory: programs are loaded as Python objects.
- No CUDA compatibility, PyTorch backend, SGLang integration, or Transformer
  execution.
- No SystemVerilog RTL, FPGA bitstream, DDR controller, or PCIe driver.
- Data memory is 64 KiB; scalar accesses are aligned 32-bit, vector accesses
  are aligned 128-bit.
- SIMD has no vector compare/branch or horizontal reduction instructions;
  scalar control flow and `VEXTRACT` handle those cases.

These are intentionally out of scope for v0.2. See
[`docs/design_decisions.md`](docs/design_decisions.md) for every architectural
choice and the alternatives considered.

## Roadmap

| Version | Goal |
| --- | --- |
| v0.1 | Single-core functional simulator |
| v0.2 | SIMD / vector execution (implemented) |
| v0.3 | Multiple execution units and parallel scheduling |
| v0.4 | Matrix compute engine |
| v0.5 | Cycle-accurate simulator |
| v0.6 | SystemVerilog implementation of the base hardware |
| v0.7 | Verilator RTL verification |
| v0.8 | FPGA synthesis and deployment |
| v0.9 | Runtime and kernel library |
| v1.0 | Run a small Transformer model |

## License

MIT.
