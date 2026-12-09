# TinyGPU v0.3 Parallel Scheduling Model

v0.3 turns the single-core simulator into a multi-core machine. This document
is the normative description of the machine configuration, the deterministic
scheduler, core identification, and barriers. The scalar and SIMD instruction
semantics remain defined in [`isa.md`](isa.md) and [`simd.md`](simd.md).

## 1. Machine model

| Parameter | Value |
| --- | --- |
| Execution units | Configurable, default 4 (`Machine(core_count=4)`) |
| Program model | SPMD: every core runs the same program |
| Scalar registers | 16 × 32 bit per core |
| Vector registers | 16 × 128 bit per core |
| Memory | One shared 64 KiB little-endian memory |
| Scheduling | Deterministic, one instruction per runnable core per cycle |
| Inter-core synchronization | `BAR` |
| Core identification | `CSRR Rd, CORE_ID` / `CSRR Rd, CORE_COUNT` |

Each core owns its PC, scalar registers, vector registers, trace, and memory
access log. Every core references the same `Memory` object, so stores from one
core are visible to loads from another.

There is no cache and no coherence protocol. The scheduler defines the
observable order of memory operations.

## 2. Scheduler cycle

`Machine.step()` executes one cycle:

```text
for core in cores ordered by core_id:
    if core.halted or core.barrier_waiting:
        skip
    else:
        execute exactly one instruction

if every non-halted core is waiting at BAR:
    release all waiting cores (PC += 1)

cycles += 1
```

Consequences:

- Runnable cores issue in ascending core-id order. Core 0's effects in a
  cycle are visible to core 1 in the same cycle, core 1's to core 2, and so on.
- A halted core is skipped forever.
- A core waiting at a barrier is skipped until the barrier is released.
- `Machine.step()` returns the number of instructions issued in that cycle.
- `Machine.run()` repeats cycles until every core halts. It returns the number
  of cycles consumed and raises `MaxStepsExceededError` when its budget runs
  out.

The model is functional: an instruction has no latency, and there are no
pipeline stalls, cache misses, or speculative effects.

## 3. Program loading

`Machine.load_program()` installs the same instruction list in every core.
This is the SPMD (single program, multiple data) model:

```python
machine = Machine(core_count=4)
machine.load_assembly(source)
machine.run()
```

Loading does not clear registers, vectors, or shared memory, so data can be
preloaded first. `Machine.restart()` rewinds every PC and clears machine
traces while preserving architectural state. `Machine.reset()` clears the
register files and the shared memory.

Independent programs per core are not exposed by the public API in v0.3;
advanced users can load directly into `machine.cores[i]`, but the scheduler
still assumes the SPMD model.

## 4. Core identification

`CSRR` reads a read-only control/status register into a scalar register:

```asm
CSRR R1, CORE_ID      # R1 = index of this core (0..core_count-1)
CSRR R2, CORE_COUNT   # R2 = number of cores in the machine
```

Numeric selectors `0` and `1` are also accepted. Aliases `COREID` and
`NCORES` are accepted by the assembler. Unknown selectors are rejected when
the instruction is constructed, decoded, or assembled.

Typical data partitioning:

```asm
CSRR R1, CORE_ID
LI   R2, 16
MUL  R3, R1, R2      # byte offset = core_id * 16
VBCAST V1, R1
VSTORE V1, [R3]      # each core writes its own 16-byte slot
```

## 5. Barriers

```asm
BAR
```

`BAR` has no operands and is an N-Type instruction.

Semantics:

- In a machine with more than one core, executing `BAR` sets
  `barrier_waiting = True` and leaves the PC on the barrier instruction.
- The core does not issue further instructions until the barrier is released.
- When every **non-halted** core is waiting at a barrier, the scheduler
  advances each waiting core past the barrier in the same cycle.
- A halted core is treated as having arrived. This prevents a barrier from
  deadlocking when some cores finish early.
- In a single-core `Core` (`core_count == 1`), `BAR` is a no-op.
- Calling `Core.step()` directly on a waiting core raises `BarrierWaitError`.

Barriers order memory operations across cores. Without a barrier, a fast core
can observe memory before a slower core reaches its store. With a barrier, all
stores issued before the barrier by every core are visible to all loads issued
after the barrier.

Example (`examples/barrier.asm`): core 0 writes `0xAA` on a longer path, while
the other cores wait at `BAR`; after release, every core loads `0xAA`.

## 6. Divergence and control flow

Cores have independent PCs and may follow different branch paths. The
scheduler simply skips halted or barrier-waiting cores; it does not require
lockstep execution.

If some cores run a long branch while others wait at a barrier, the waiting
cores stay idle until the slow cores arrive. If no runnable core exists and no
barrier is releaseable, the machine raises `MaxStepsExceededError` after the
cycle budget, which surfaces deadlocks instead of hanging.

## 7. Traces and memory log

Machine-wide records include the cycle and core:

```python
MachineTraceEntry(cycle, core_id, pc, instruction)
MachineMemoryAccess(cycle, core_id, pc, kind, address, value)
```

`machine.dump_trace()` renders one line per issued instruction:

```text
[0000] C0 [0000] CSRR R1, CORE_ID
[0000] C1 [0000] CSRR R1, CORE_ID
...
```

Memory accesses remain four separate 32-bit records for a `VSTORE`/`VLOAD`,
now annotated with the issuing core and cycle.

## 8. Public API summary

```python
machine = Machine(core_count=4, max_cycles=10000)
machine.load_assembly(source)
machine.load_assembly_file(path)
machine.load_program(instructions)

machine.step()
machine.run(max_cycles=10000, debug=True)

machine.read_register(core_id, "R1")
machine.write_register(core_id, "R1", value)
machine.read_vector(core_id, "V1")
machine.write_vector(core_id, "V1", values)
machine.read_memory(address)
machine.write_memory(address, value)

machine.dump_registers(core_id, nonzero_only=True)
machine.dump_vectors(core_id, nonzero_only=True)
machine.dump_trace()
machine.dump_state()
```

## 9. Current scheduling limitations

- Not cycle-accurate: no pipeline, latency, cache, or bandwidth model.
- No preemption, work queues, or independent kernels per core.
- No atomics, fences, semaphores, or memory consistency model beyond the
  deterministic scheduler order and `BAR`.
- No warp-level SIMT: SIMD is four lanes inside one core, not four threads.
- Core count is fixed at construction; cores cannot be hot-plugged.
- Barrier participation is machine-wide; there are no partial barriers.
