"""Multi-core TinyGPU machine and deterministic parallel scheduler.

v0.3 adds execution units on top of the v0.2 scalar + SIMD core.  A
:class:`Machine` owns:

* a configurable number of :class:`~tinygpu.core.Core` execution units,
* one shared 64 KiB data memory,
* a single program loaded into every core (SPMD model), and
* a deterministic scheduler that executes one instruction per runnable core
  per machine cycle.

The scheduler is functional, not cycle-accurate: instruction latencies,
pipeline hazards, and cache effects are not modelled.  Within a cycle cores
issue in ascending core-id order, so memory effects are deterministic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .assembler import assemble
from .core import Core
from .exceptions import (
    CoreIndexError,
    EmptyProgramError,
    ExecutionHaltedError,
    MaxStepsExceededError,
)
from .instruction import Instruction
from .memory import Memory
from .registers import REGISTER_COUNT, validate_index
from .vector import (
    LANE_COUNT,
    VECTOR_COUNT,
    VectorValue,
    validate_lane,
    validate_vector_index,
)

DEFAULT_CORE_COUNT = 4
DEFAULT_MAX_CYCLES = 10_000


@dataclass(frozen=True, slots=True)
class MachineTraceEntry:
    """One instruction issued by one core in one machine cycle."""

    cycle: int
    core_id: int
    pc: int
    instruction: Instruction


@dataclass(frozen=True, slots=True)
class MachineMemoryAccess:
    """One memory access with its machine-wide issue coordinates."""

    cycle: int
    core_id: int
    pc: int
    kind: Literal["read", "write"]
    address: int
    value: int


def _register_index(register: str | int) -> int:
    """Accept ``3``, ``"R3"``, or ``"r3"`` and return a scalar index."""

    if isinstance(register, str):
        text = register.strip()
        if len(text) >= 2 and text[0] in "Rr":
            text = text[1:]
        try:
            index = int(text, 10)
        except ValueError as exc:
            raise ValueError(f"invalid register name '{register}'") from exc
    elif isinstance(register, int) and not isinstance(register, bool):
        index = register
    else:
        raise TypeError(f"register must be a name or int, got {register!r}")
    return validate_index(index)


def _vector_index(register: str | int) -> int:
    """Accept ``3``, ``"V3"``, or ``"v3"`` and return a vector index."""

    if isinstance(register, str):
        text = register.strip()
        if len(text) >= 2 and text[0] in "Vv":
            text = text[1:]
        try:
            index = int(text, 10)
        except ValueError as exc:
            raise ValueError(f"invalid vector register name '{register}'") from exc
    elif isinstance(register, int) and not isinstance(register, bool):
        index = register
    else:
        raise TypeError(f"vector register must be a name or int, got {register!r}")
    return validate_vector_index(index)


class Machine:
    """A deterministic multi-core TinyGPU machine."""

    def __init__(
        self,
        core_count: int = DEFAULT_CORE_COUNT,
        memory: Memory | None = None,
        max_cycles: int = DEFAULT_MAX_CYCLES,
    ) -> None:
        if isinstance(core_count, bool) or not isinstance(core_count, int):
            raise TypeError(f"core_count must be an int, got {core_count!r}")
        if core_count < 1:
            raise ValueError("core_count must be at least 1")
        if isinstance(max_cycles, bool) or not isinstance(max_cycles, int):
            raise TypeError(f"max_cycles must be an int, got {max_cycles!r}")
        if max_cycles < 1:
            raise ValueError("max_cycles must be positive")
        if memory is not None and not isinstance(memory, Memory):
            raise TypeError(f"memory must be a Memory, got {memory!r}")

        self.core_count = core_count
        self.max_cycles = max_cycles
        self.memory = memory if memory is not None else Memory()
        self.cores: list[Core] = [
            Core(memory=self.memory, core_id=index, core_count=core_count)
            for index in range(core_count)
        ]
        self.cycles = 0
        self.trace: list[MachineTraceEntry] = []
        self.memory_log: list[MachineMemoryAccess] = []

    # ------------------------------------------------------------------
    # Program loading and state control
    # ------------------------------------------------------------------
    @property
    def halted(self) -> bool:
        """True once every core has executed HALT."""

        return all(core.halted for core in self.cores)

    def core(self, core_id: int) -> Core:
        """Return one core after validating its index."""

        if isinstance(core_id, bool) or not isinstance(core_id, int):
            raise CoreIndexError(f"core id must be an int, got {core_id!r}")
        if not 0 <= core_id < self.core_count:
            raise CoreIndexError(
                f"core id {core_id} out of range (expected 0..{self.core_count - 1})"
            )
        return self.cores[core_id]

    def load_program(self, program: Sequence[Instruction] | Sequence[int]) -> None:
        """Load the same program into every core (SPMD execution)."""

        if not program:
            raise EmptyProgramError("cannot load an empty program")
        for core in self.cores:
            core.load_program(program)
        self.restart()

    def load_assembly(self, source: str) -> None:
        """Assemble ``source`` and load it into every core."""

        self.load_program(assemble(source))

    def load_assembly_file(self, path: str | Path) -> None:
        """Read, assemble, and load a ``.asm`` file."""

        self.load_assembly(Path(path).read_text(encoding="utf-8"))

    def restart(self) -> None:
        """Rewind every core while keeping programs, registers, and memory."""

        for core in self.cores:
            core.restart()
        self.cycles = 0
        self.trace = []
        self.memory_log = []

    def reset(self, clear_program: bool = False) -> None:
        """Clear registers, vectors, and the shared memory, then restart."""

        for core in self.cores:
            core.reset(clear_program=clear_program)
        self.restart()

    # ------------------------------------------------------------------
    # Scheduling
    # ------------------------------------------------------------------
    def step(self) -> int:
        """Run one scheduler cycle and return the instructions issued.

        Every core that is neither halted nor waiting at a barrier executes
        exactly one instruction.  Cores issue in ascending id order, which
        makes the functional interleaving deterministic.  A barrier is
        released once every non-halted core is waiting at it.
        """

        if self.halted:
            raise ExecutionHaltedError("machine has halted")
        if not any(core.program for core in self.cores):
            raise EmptyProgramError("no program loaded")

        cycle = self.cycles
        executed = 0
        for core in self.cores:
            if core.halted or core.barrier_waiting:
                continue
            pc = core.pc
            log_start = len(core.memory_log)
            core.step()
            instruction = core.current_instruction
            if instruction is None:  # pragma: no cover - defensive
                raise RuntimeError("core executed without an instruction")
            self.trace.append(
                MachineTraceEntry(
                    cycle=cycle,
                    core_id=core.core_id,
                    pc=pc,
                    instruction=instruction,
                )
            )
            for access in core.memory_log[log_start:]:
                self.memory_log.append(
                    MachineMemoryAccess(
                        cycle=cycle,
                        core_id=core.core_id,
                        pc=access.pc,
                        kind=access.kind,
                        address=access.address,
                        value=access.value,
                    )
                )
            executed += 1

        self._release_ready_barriers()
        self.cycles += 1
        return executed

    def run(
        self,
        max_cycles: int | None = None,
        debug: bool = False,
    ) -> int:
        """Execute until every core halts and return the cycles consumed.

        ``max_cycles`` defaults to the machine configuration and is measured
        per call.  Exceeding it raises :class:`MaxStepsExceededError`.
        """

        budget = self.max_cycles if max_cycles is None else max_cycles
        if isinstance(budget, bool) or not isinstance(budget, int):
            raise TypeError(f"max_cycles must be an int, got {budget!r}")
        if budget < 1:
            raise ValueError("max_cycles must be positive")

        start_cycles = self.cycles
        start_trace = len(self.trace)
        while not self.halted:
            if self.cycles - start_cycles >= budget:
                raise MaxStepsExceededError(f"machine did not halt within {budget} cycle(s)")
            self.step()

        if debug:
            self._print_debug(start_trace, start_cycles)
        return self.cycles - start_cycles

    def _release_ready_barriers(self) -> None:
        active = [core for core in self.cores if not core.halted]
        if active and all(core.barrier_waiting for core in active):
            for core in active:
                core.release_barrier()

    # ------------------------------------------------------------------
    # External state access
    # ------------------------------------------------------------------
    def read_register(self, core_id: int, register: str | int) -> int:
        return self.core(core_id).registers.read(_register_index(register))

    def write_register(self, core_id: int, register: str | int, value: int) -> None:
        self.core(core_id).registers.write(_register_index(register), value)

    def read_vector(self, core_id: int, register: str | int) -> VectorValue:
        return self.core(core_id).vectors.read(_vector_index(register))

    def read_vector_lane(self, core_id: int, register: str | int, lane: int) -> int:
        return self.core(core_id).vectors.read_lane(_vector_index(register), validate_lane(lane))

    def write_vector(self, core_id: int, register: str | int, values: Sequence[int] | int) -> None:
        vectors = self.core(core_id).vectors
        index = _vector_index(register)
        if isinstance(values, int) and not isinstance(values, bool):
            vectors.broadcast(index, values)
        else:
            vectors.write(index, values)

    def write_vector_lane(self, core_id: int, register: str | int, lane: int, value: int) -> None:
        self.core(core_id).vectors.write_lane(_vector_index(register), validate_lane(lane), value)

    def read_memory(self, address: int, size: int = 4) -> int:
        core = self.cores[0]
        if size == 4:
            return core.memory.read_u32(address)
        if size == 1:
            return core.memory.read_u8(address)
        raise ValueError(f"size must be 1 or 4, got {size}")

    def write_memory(self, address: int, value: int, size: int = 4) -> None:
        core = self.cores[0]
        if size == 4:
            core.memory.write_u32(address, value)
        elif size == 1:
            core.memory.write_u8(address, value)
        else:
            raise ValueError(f"size must be 1 or 4, got {size}")

    def read_memory_bytes(self, address: int, length: int) -> bytes:
        return self.memory.read_bytes(address, length)

    def write_memory_bytes(self, address: int, data: bytes | bytearray | list[int]) -> None:
        self.memory.write_bytes(address, data)

    # ------------------------------------------------------------------
    # Debug output
    # ------------------------------------------------------------------
    def dump_registers(self, core_id: int, nonzero_only: bool = False) -> str:
        """Return a formatted scalar register dump for one core."""

        lines: list[str] = []
        for index, value in (
            self.core(core_id).snapshot_registers(nonzero_only=nonzero_only).items()
        ):
            lines.append(f"R{index} = {value} (0x{value:08X})")
        return "\n".join(lines)

    def dump_vectors(self, core_id: int, nonzero_only: bool = False) -> str:
        """Return a formatted vector register dump for one core."""

        lines: list[str] = []
        for index, lanes in self.core(core_id).snapshot_vectors(nonzero_only=nonzero_only).items():
            lane_text = ", ".join(str(value) for value in lanes)
            hex_text = ", ".join(f"0x{value:08X}" for value in lanes)
            lines.append(f"V{index} = [{lane_text}] ({hex_text})")
        return "\n".join(lines)

    def dump_trace(self) -> str:
        """Return the machine trace as text, one issued instruction per line."""

        return "\n".join(
            f"[{entry.cycle:04d}] C{entry.core_id} [{entry.pc:04d}] {entry.instruction}"
            for entry in self.trace
        )

    def dump_state(self) -> str:
        """Return a compact state dump for every core."""

        lines = [
            f"Cores = {self.core_count}",
            f"Cycles = {self.cycles}",
            f"Halted = {self.halted}",
        ]
        for core in self.cores:
            lines.append(f"Core {core.core_id}: PC={core.pc} halted={core.halted}")
            registers = self.dump_registers(core.core_id, nonzero_only=True)
            if registers:
                lines.append(registers)
            vectors = self.dump_vectors(core.core_id, nonzero_only=True)
            if vectors:
                lines.append(vectors)
        return "\n".join(lines)

    def _print_debug(self, trace_start: int, cycle_start: int) -> None:
        for entry in self.trace[trace_start:]:
            print(f"[{entry.cycle:04d}] C{entry.core_id} [{entry.pc:04d}] {entry.instruction}")
        print()
        print("Execution completed." if self.halted else "Execution paused.")
        print(f"Cycles: {self.cycles - cycle_start}")
        print(f"Instructions: {len(self.trace) - trace_start}")
        for core in self.cores:
            print()
            print(f"Core {core.core_id}:")
            registers = self.dump_registers(core.core_id, nonzero_only=True)
            print(registers if registers else "(all registers zero)")
            vectors = self.dump_vectors(core.core_id, nonzero_only=True)
            if vectors:
                print(vectors)


__all__ = [
    "DEFAULT_CORE_COUNT",
    "DEFAULT_MAX_CYCLES",
    "Machine",
    "MachineMemoryAccess",
    "MachineTraceEntry",
    "LANE_COUNT",
    "REGISTER_COUNT",
    "VECTOR_COUNT",
]
