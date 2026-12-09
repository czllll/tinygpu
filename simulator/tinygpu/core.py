"""TinyGPU single-core execution unit.

A :class:`Core` is one execution unit.  v0.3 instantiates several cores
inside a :class:`~tinygpu.machine.Machine`; each core has private scalar and
vector registers but shares the machine memory.  The core implements the
behavioural Fetch -> Decode -> Execute loop:

* Fetch: read the instruction at ``pc`` from the loaded program.
* Decode: the program is stored as validated :class:`Instruction` objects;
  encoded words are decoded when the program is loaded.
* Execute: read registers, call the ALU or memory subsystem, write back the
  result, and compute the next PC.

The core is deliberately stateful but contains no hidden Python shortcuts:
every result is produced by executing the loaded instructions one at a time.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from .alu import ALU, add, and_, div, mul, not_, or_, sar, shl, shr, sub, xor
from .exceptions import (
    BarrierWaitError,
    EmptyProgramError,
    ExecutionHaltedError,
    IllegalInstructionError,
    IllegalOpcodeError,
    MaxStepsExceededError,
    ProgramCounterError,
)
from .instruction import CSR, Instruction, Opcode
from .memory import Memory
from .registers import RegisterFile
from .vector import VectorRegisterFile

DEFAULT_MAX_STEPS = 10_000


@dataclass(frozen=True, slots=True)
class TraceEntry:
    """One executed instruction, captured for debugging."""

    pc: int
    instruction: Instruction


@dataclass(frozen=True, slots=True)
class MemoryAccess:
    """One successful memory access, captured for debugging."""

    pc: int
    kind: Literal["read", "write"]
    address: int
    value: int


class Core:
    """One TinyGPU execution unit with private register files."""

    def __init__(
        self,
        memory: Memory | None = None,
        core_id: int = 0,
        core_count: int = 1,
    ) -> None:
        if isinstance(core_count, bool) or not isinstance(core_count, int):
            raise TypeError(f"core_count must be an int, got {core_count!r}")
        if core_count < 1:
            raise ValueError("core_count must be at least 1")
        if isinstance(core_id, bool) or not isinstance(core_id, int):
            raise TypeError(f"core_id must be an int, got {core_id!r}")
        if not 0 <= core_id < core_count:
            raise ValueError(f"core_id {core_id} out of range for {core_count} core(s)")

        self.core_id = core_id
        self.core_count = core_count
        self.alu = ALU()
        self.registers = RegisterFile()
        self.vectors = VectorRegisterFile()
        self.memory = memory if memory is not None else Memory()
        self._program: list[Instruction] = []
        self.pc: int = 0
        self.halted: bool = False
        self.barrier_waiting: bool = False
        self.step_count: int = 0
        self.current_instruction: Instruction | None = None
        self.trace: list[TraceEntry] = []
        self.memory_log: list[MemoryAccess] = []

    # ------------------------------------------------------------------
    # Program loading and state control
    # ------------------------------------------------------------------
    @property
    def program(self) -> tuple[Instruction, ...]:
        return tuple(self._program)

    def load_program(self, program: Sequence[Instruction] | Sequence[int]) -> None:
        """Load a program as ``Instruction`` objects or 32-bit encoded words.

        Loading resets the PC, HALT state, trace, and step counter.  Registers
        and memory are preserved so callers can preload data before loading a
        program.
        """

        instructions: list[Instruction] = []
        for entry in program:
            if isinstance(entry, Instruction):
                instructions.append(entry)
            elif isinstance(entry, int) and not isinstance(entry, bool):
                instructions.append(Instruction.decode(entry))
            else:
                raise TypeError(
                    f"program entries must be Instruction objects or encoded ints, got {entry!r}"
                )
        if not instructions:
            raise EmptyProgramError("cannot load an empty program")
        self._program = instructions
        self.restart()

    def restart(self) -> None:
        """Reset execution state while keeping program, registers, and memory."""

        self.pc = 0
        self.halted = False
        self.barrier_waiting = False
        self.step_count = 0
        self.current_instruction = None
        self.trace = []
        self.memory_log = []

    def release_barrier(self) -> None:
        """Leave a pending ``BAR`` and advance the PC past it.

        The multi-core scheduler calls this once every active core has reached
        the barrier.
        """

        if not self.barrier_waiting:
            raise BarrierWaitError("core is not waiting at a barrier")
        self.barrier_waiting = False
        self.pc += 1

    def reset(self, clear_program: bool = False) -> None:
        """Clear registers, vectors, and memory, then restart execution."""

        self.registers.reset()
        self.vectors.reset()
        self.memory.reset()
        if clear_program:
            self._program = []
        self.restart()

    def preload_memory(self, address: int, data: bytes | bytearray | list[int]) -> None:
        """Copy data into memory before execution starts."""

        self.memory.write_bytes(address, data)

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def step(self) -> Instruction:
        """Fetch, decode, and execute exactly one instruction.

        Returns the executed instruction.  Raises
        :class:`ExecutionHaltedError` if the program already halted and
        :class:`ProgramCounterError` if the PC is outside the program.
        """

        if self.halted:
            raise ExecutionHaltedError("core has halted")
        if self.barrier_waiting:
            raise BarrierWaitError(f"core {self.core_id} is waiting at a barrier")
        if not self._program:
            raise EmptyProgramError("no program loaded")
        if not 0 <= self.pc < len(self._program):
            raise ProgramCounterError(
                f"PC={self.pc} outside program of {len(self._program)} instruction(s)"
            )

        instruction = self._program[self.pc]
        self.current_instruction = instruction
        self.trace.append(TraceEntry(pc=self.pc, instruction=instruction))
        self._execute(instruction)
        self.step_count += 1
        return instruction

    def run(self, max_steps: int = DEFAULT_MAX_STEPS) -> int:
        """Execute until HALT and return the number of instructions executed.

        ``max_steps`` guards against infinite loops and is measured per call.
        """

        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        executed = 0
        while not self.halted:
            if executed >= max_steps:
                raise MaxStepsExceededError(f"program did not halt within {max_steps} step(s)")
            self.step()
            executed += 1
        return executed

    # ------------------------------------------------------------------
    # Instruction execution
    # ------------------------------------------------------------------
    def _execute(self, instruction: Instruction) -> None:
        op = instruction.opcode
        pc = self.pc
        next_pc = pc + 1

        if op is Opcode.MOV:
            self._write(instruction.rd, self._read(instruction.rs1))
        elif op is Opcode.LI:
            self._write(instruction.rd, instruction.imm & 0xFFFF_FFFF)
        elif op is Opcode.LUI:
            self._write(instruction.rd, ((instruction.imm & 0x3FFFF) << 14) & 0xFFFF_FFFF)
        elif op is Opcode.ADD:
            self._write(
                instruction.rd, add(self._read(instruction.rs1), self._read(instruction.rs2))
            )
        elif op is Opcode.SUB:
            self._write(
                instruction.rd, sub(self._read(instruction.rs1), self._read(instruction.rs2))
            )
        elif op is Opcode.MUL:
            self._write(
                instruction.rd, mul(self._read(instruction.rs1), self._read(instruction.rs2))
            )
        elif op is Opcode.DIV:
            self._write(
                instruction.rd, div(self._read(instruction.rs1), self._read(instruction.rs2))
            )
        elif op is Opcode.ADDI:
            self._write(instruction.rd, add(self._read(instruction.rs1), instruction.imm))
        elif op is Opcode.AND:
            self._write(
                instruction.rd, and_(self._read(instruction.rs1), self._read(instruction.rs2))
            )
        elif op is Opcode.OR:
            self._write(
                instruction.rd, or_(self._read(instruction.rs1), self._read(instruction.rs2))
            )
        elif op is Opcode.XOR:
            self._write(
                instruction.rd, xor(self._read(instruction.rs1), self._read(instruction.rs2))
            )
        elif op is Opcode.NOT:
            self._write(instruction.rd, not_(self._read(instruction.rs1)))
        elif op is Opcode.SHL:
            self._write(
                instruction.rd, shl(self._read(instruction.rs1), self._read(instruction.rs2))
            )
        elif op is Opcode.SHR:
            self._write(
                instruction.rd, shr(self._read(instruction.rs1), self._read(instruction.rs2))
            )
        elif op is Opcode.SAR:
            self._write(
                instruction.rd, sar(self._read(instruction.rs1), self._read(instruction.rs2))
            )
        elif op is Opcode.LOAD:
            address = self._read(instruction.rs1) + instruction.imm
            value = self.memory.read_u32(address)
            self.memory_log.append(MemoryAccess(pc=pc, kind="read", address=address, value=value))
            self._write(instruction.rd, value)
        elif op is Opcode.STORE:
            address = self._read(instruction.rs1) + instruction.imm
            value = self._read(instruction.rd)
            self.memory.write_u32(address, value)
            self.memory_log.append(MemoryAccess(pc=pc, kind="write", address=address, value=value))
        elif op is Opcode.VMOV:
            self._vwrite(instruction.rd, self._vread(instruction.rs1))
        elif op is Opcode.VLI:
            value = instruction.imm & 0xFFFF_FFFF
            self._vwrite(instruction.rd, (value, value, value, value))
        elif op in (
            Opcode.VADD,
            Opcode.VSUB,
            Opcode.VMUL,
            Opcode.VDIV,
            Opcode.VAND,
            Opcode.VOR,
            Opcode.VXOR,
            Opcode.VSHL,
            Opcode.VSHR,
            Opcode.VSAR,
        ):
            fn = {
                Opcode.VADD: add,
                Opcode.VSUB: sub,
                Opcode.VMUL: mul,
                Opcode.VDIV: div,
                Opcode.VAND: and_,
                Opcode.VOR: or_,
                Opcode.VXOR: xor,
                Opcode.VSHL: shl,
                Opcode.VSHR: shr,
                Opcode.VSAR: sar,
            }[op]
            self._lane_binary(instruction, fn)
        elif op is Opcode.VNOT:
            self._vwrite(
                instruction.rd,
                tuple(not_(value) for value in self._vread(instruction.rs1)),
            )
        elif op is Opcode.VBCAST:
            self.vectors.broadcast(instruction.rd, self._read(instruction.rs1))
        elif op is Opcode.VEXTRACT:
            value = self.vectors.read_lane(instruction.rs1, instruction.rs2)
            self._write(instruction.rd, value)
        elif op is Opcode.VINSERT:
            self.vectors.write_lane(instruction.rd, instruction.rs2, self._read(instruction.rs1))
        elif op is Opcode.VLOAD:
            address = self._read(instruction.rs1) + instruction.imm
            values = self.memory.read_u32x4(address)
            self._log_vector_access(pc, "read", address, values)
            self._vwrite(instruction.rd, values)
        elif op is Opcode.VSTORE:
            address = self._read(instruction.rs1) + instruction.imm
            values = self._vread(instruction.rd)
            self.memory.write_u32x4(address, values)
            self._log_vector_access(pc, "write", address, values)
        elif op is Opcode.JMP:
            next_pc = pc + 1 + instruction.imm
        elif op is Opcode.BEQ:
            if self._read(instruction.rs1) == self._read(instruction.rs2):
                next_pc = pc + 1 + instruction.imm
        elif op is Opcode.BNE:
            if self._read(instruction.rs1) != self._read(instruction.rs2):
                next_pc = pc + 1 + instruction.imm
        elif op is Opcode.CSRR:
            csr = CSR(instruction.imm)
            if csr is CSR.CORE_ID:
                self._write(instruction.rd, self.core_id)
            elif csr is CSR.CORE_COUNT:
                self._write(instruction.rd, self.core_count)
            else:  # pragma: no cover - CSR is exhaustive
                raise IllegalInstructionError(f"unknown control register {csr!r}")
        elif op is Opcode.BAR:
            # A single core trivially satisfies a barrier.  In a multi-core
            # machine the scheduler releases every waiting core together.
            if self.core_count > 1:
                self.barrier_waiting = True
                next_pc = pc
        elif op is Opcode.HALT:
            self.halted = True
        else:  # pragma: no cover - Opcode is exhaustive
            raise IllegalOpcodeError(f"unimplemented opcode {op!r}")

        self.pc = next_pc

    def _read(self, index: int) -> int:
        return self.registers.read(index)

    def _write(self, index: int, value: int) -> None:
        self.registers.write(index, value)

    def _vread(self, index: int) -> tuple[int, int, int, int]:
        return self.vectors.read(index)

    def _vwrite(self, index: int, values: Sequence[int]) -> None:
        self.vectors.write(index, values)

    def _lane_binary(self, instruction: Instruction, operation: Callable[[int, int], int]) -> None:
        left = self._vread(instruction.rs1)
        right = self._vread(instruction.rs2)
        self._vwrite(
            instruction.rd,
            tuple(operation(a, b) for a, b in zip(left, right, strict=True)),
        )

    def _log_vector_access(
        self,
        pc: int,
        kind: Literal["read", "write"],
        address: int,
        values: Sequence[int],
    ) -> None:
        for lane, value in enumerate(values):
            self.memory_log.append(
                MemoryAccess(
                    pc=pc,
                    kind=kind,
                    address=address + lane * 4,
                    value=value,
                )
            )

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------
    def snapshot_registers(self, nonzero_only: bool = False) -> dict[int, int]:
        return self.registers.snapshot(nonzero_only=nonzero_only)

    def snapshot_vectors(self, nonzero_only: bool = False) -> dict[int, tuple[int, int, int, int]]:
        return self.vectors.snapshot(nonzero_only=nonzero_only)

    def dump_trace(self) -> list[str]:
        """Return the execution trace formatted as ``[pc] instruction`` lines."""

        return [f"[{entry.pc:04d}] {entry.instruction}" for entry in self.trace]

    def memory_accesses(self, start: int = 0, limit: int | None = None) -> list[MemoryAccess]:
        """Return a slice of the memory access log."""

        end = None if limit is None else start + limit
        return self.memory_log[start:end]
