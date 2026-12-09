"""Public TinyGPU facade.

Users interact with :class:`TinyGPU` instead of the internal core, register
file, and memory objects.  The facade is intentionally thin: every method
delegates to the simulator modules so hardware-relevant behaviour remains in
the corresponding component.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .alu import to_signed
from .assembler import Assembler
from .core import DEFAULT_MAX_STEPS, Core, MemoryAccess, TraceEntry
from .instruction import Instruction
from .registers import REGISTER_COUNT, validate_index
from .vector import (
    LANE_COUNT,
    VECTOR_COUNT,
    VectorValue,
    validate_lane,
    validate_vector_index,
)


def _register_index(register: str | int) -> int:
    """Accept ``3``, ``"R3"``, or ``"r3"`` and return an index."""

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


class TinyGPU:
    """A complete TinyGPU v0.1 machine.

    Example::

        gpu = TinyGPU()
        gpu.load_assembly('LI R1, 10\\nLI R2, 20\\nADD R3, R1, R2\\nHALT')
        gpu.run()
        assert gpu.read_register("R3") == 30
    """

    def __init__(self) -> None:
        self._core = Core()
        self._assembler = Assembler()

    # ------------------------------------------------------------------
    # Program loading
    # ------------------------------------------------------------------
    def load_assembly(self, source: str) -> TinyGPU:
        """Assemble and load a program from assembly text."""

        program = self._assembler.assemble(source)
        self._core.load_program(program)
        return self

    def load_assembly_file(self, path: str | Path) -> TinyGPU:
        """Assemble and load a program from a ``.asm`` file."""

        self.load_assembly(Path(path).read_text(encoding="utf-8"))
        return self

    def load_program(self, program: Sequence[Instruction] | Sequence[int]) -> TinyGPU:
        """Load ``Instruction`` objects or encoded 32-bit words."""

        self._core.load_program(program)
        return self

    def load_words(self, words: Sequence[int]) -> TinyGPU:
        """Load a sequence of encoded 32-bit instruction words."""

        self._core.load_program(words)
        return self

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------
    def step(self) -> Instruction:
        """Execute one instruction and return it."""

        return self._core.step()

    def run(self, max_steps: int = DEFAULT_MAX_STEPS, debug: bool = False) -> int:
        """Run until HALT, returning the number of instructions executed.

        With ``debug=True`` a compact execution trace and final register state
        are printed.  Logging is silent by default.
        """

        trace_start = len(self._core.trace)
        executed = self._core.run(max_steps=max_steps)
        if debug:
            self._print_debug(trace_start)
        return executed

    def reset(self, clear_program: bool = False) -> None:
        """Clear registers, vectors, and memory and rewind the PC.

        The loaded program is preserved unless ``clear_program=True``.
        """

        self._core.reset(clear_program=clear_program)

    def restart(self) -> None:
        """Rewind execution without changing registers, memory, or program."""

        self._core.restart()

    # ------------------------------------------------------------------
    # Register and memory access
    # ------------------------------------------------------------------
    def read_register(self, register: str | int) -> int:
        """Read a register by index or name (``"R3"``)."""

        return self._core.registers.read(_register_index(register))

    def write_register(self, register: str | int, value: int) -> None:
        """Write a 32-bit value to a register.  Writes to R0 are ignored."""

        self._core.registers.write(_register_index(register), value)

    def read_vector(self, register: str | int) -> VectorValue:
        """Read all four 32-bit lanes of a vector register."""

        return self._core.vectors.read(_vector_index(register))

    def read_vector_lane(self, register: str | int, lane: int) -> int:
        """Read one lane of a vector register."""

        return self._core.vectors.read_lane(_vector_index(register), validate_lane(lane))

    def write_vector(self, register: str | int, values: Sequence[int] | int) -> None:
        """Write a vector register.

        A sequence must contain exactly four lane values.  A single integer is
        broadcast to all four lanes.
        """

        index = _vector_index(register)
        if isinstance(values, int) and not isinstance(values, bool):
            self._core.vectors.broadcast(index, values)
        else:
            self._core.vectors.write(index, values)

    def write_vector_lane(self, register: str | int, lane: int, value: int) -> None:
        """Write one lane of a vector register and preserve the others."""

        self._core.vectors.write_lane(_vector_index(register), validate_lane(lane), value)

    def read_memory(self, address: int, size: int = 4) -> int:
        """Read 1 or 4 bytes from memory (little-endian for ``size=4``)."""

        if size == 1:
            return self._core.memory.read_u8(address)
        if size == 4:
            return self._core.memory.read_u32(address)
        raise ValueError("size must be 1 or 4")

    def write_memory(self, address: int, value: int, size: int = 4) -> None:
        """Write 1 or 4 bytes to memory."""

        if size == 1:
            self._core.memory.write_u8(address, value)
        elif size == 4:
            self._core.memory.write_u32(address, value)
        else:
            raise ValueError("size must be 1 or 4")

    def read_memory_bytes(self, address: int, length: int) -> bytes:
        return self._core.memory.read_bytes(address, length)

    def write_memory_bytes(self, address: int, data: bytes | bytearray | list[int]) -> None:
        self._core.memory.write_bytes(address, data)

    # ------------------------------------------------------------------
    # State inspection
    # ------------------------------------------------------------------
    @property
    def pc(self) -> int:
        return self._core.pc

    @property
    def halted(self) -> bool:
        return self._core.halted

    @property
    def step_count(self) -> int:
        return self._core.step_count

    @property
    def current_instruction(self) -> Instruction | None:
        return self._core.current_instruction

    @property
    def program(self) -> tuple[Instruction, ...]:
        return self._core.program

    @property
    def trace(self) -> tuple[TraceEntry, ...]:
        return tuple(self._core.trace)

    @property
    def memory_log(self) -> tuple[MemoryAccess, ...]:
        return tuple(self._core.memory_log)

    @property
    def core(self) -> Core:
        """Direct access for advanced debugging and future extensions."""

        return self._core

    def dump_registers(self, nonzero_only: bool = False) -> str:
        """Return a formatted register dump."""

        lines: list[str] = []
        for index, value in self._core.snapshot_registers(nonzero_only=nonzero_only).items():
            lines.append(f"R{index} = {value} (0x{value:08X})")
        return "\n".join(lines)

    def dump_vectors(self, nonzero_only: bool = False) -> str:
        """Return a formatted vector register dump."""

        lines: list[str] = []
        for index, lanes in self._core.snapshot_vectors(nonzero_only=nonzero_only).items():
            lane_text = ", ".join(str(value) for value in lanes)
            hex_text = ", ".join(f"0x{value:08X}" for value in lanes)
            lines.append(f"V{index} = [{lane_text}] ({hex_text})")
        return "\n".join(lines)

    def dump_memory(self, start: int = 0, length: int = 64) -> str:
        """Return a hex dump of ``length`` bytes starting at ``start``."""

        if length < 0:
            raise ValueError("length must not be negative")
        data = self._core.memory.read_bytes(start, length)
        if not data:
            return ""
        lines: list[str] = []
        for offset in range(0, len(data), 16):
            chunk = data[offset : offset + 16]
            address = start + offset
            hex_bytes = " ".join(f"{byte:02X}" for byte in chunk)
            ascii_bytes = "".join(chr(byte) if 32 <= byte < 127 else "." for byte in chunk)
            lines.append(f"0x{address:04X}: {hex_bytes:<47}  |{ascii_bytes:<16}|")
        return "\n".join(lines)

    def dump_state(self) -> str:
        """Return a compact combined execution state dump."""

        pc = f"0x{self.pc:04X}"
        instruction = self.current_instruction
        current = str(instruction) if instruction is not None else "<none>"
        parts = [
            f"PC = {pc} ({self.pc})",
            f"Halted = {self.halted}",
            f"Steps = {self.step_count}",
            f"Current instruction = {current}",
            f"Registers:\n{self.dump_registers(nonzero_only=True)}",
        ]
        vector_dump = self.dump_vectors(nonzero_only=True)
        if vector_dump:
            parts.append(f"Vectors:\n{vector_dump}")
        return "\n".join(parts)

    def dump_trace(self) -> str:
        """Return the execution trace as text."""

        return "\n".join(self._core.dump_trace())

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------
    def _print_debug(self, trace_start: int) -> None:
        for entry in self._core.trace[trace_start:]:
            print(f"[{entry.pc:04d}] {entry.instruction}")
        print()
        print("Execution completed." if self.halted else "Execution paused.")
        print(f"Steps: {len(self._core.trace) - trace_start}")
        print()
        print("Registers:")
        snapshot = self._core.snapshot_registers(nonzero_only=True)
        if not snapshot:
            print("(all zero)")
        for index, value in snapshot.items():
            signed = to_signed(value)
            signed_text = f" (signed {signed})" if signed < 0 else ""
            print(f"R{index} = {value}{signed_text}")
        vector_snapshot = self._core.snapshot_vectors(nonzero_only=True)
        if vector_snapshot:
            print()
            print("Vectors:")
            for index, lanes in vector_snapshot.items():
                lane_text = ", ".join(str(value) for value in lanes)
                print(f"V{index} = [{lane_text}]")


__all__ = ["TinyGPU", "REGISTER_COUNT", "VECTOR_COUNT", "LANE_COUNT"]
