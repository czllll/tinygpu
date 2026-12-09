"""TinyGPU register file.

The file contains 16 architecturally visible 32-bit registers.  ``R0`` is a
hard-wired zero register: reads always return zero and writes are discarded.
"""

from __future__ import annotations

from .exceptions import RegisterIndexError

REGISTER_COUNT = 16
WORD_MASK = 0xFFFF_FFFF
ZERO_REGISTER = 0


def validate_index(index: int) -> int:
    """Validate a register index and return it as an ``int``."""

    if isinstance(index, bool) or not isinstance(index, int):
        raise RegisterIndexError(f"register index must be an int, got {index!r}")
    if not 0 <= index < REGISTER_COUNT:
        raise RegisterIndexError(
            f"register index {index} out of range (expected 0..{REGISTER_COUNT - 1})"
        )
    return index


class RegisterFile:
    """16 x 32-bit register file with a hard-wired zero register."""

    def __init__(self) -> None:
        self._registers: list[int] = [0] * REGISTER_COUNT

    def read(self, index: int) -> int:
        """Return the 32-bit value stored in ``index``.

        Reading ``R0`` always yields zero.
        """

        index = validate_index(index)
        if index == ZERO_REGISTER:
            return 0
        return self._registers[index]

    def write(self, index: int, value: int) -> None:
        """Write the low 32 bits of ``value`` to ``index``.

        Writes to ``R0`` are ignored, matching a hard-wired zero register.
        """

        index = validate_index(index)
        if index == ZERO_REGISTER:
            return
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"register value must be an int, got {value!r}")
        self._registers[index] = value & WORD_MASK

    def snapshot(self, nonzero_only: bool = False) -> dict[int, int]:
        """Export the register state as a plain dictionary."""

        result: dict[int, int] = {}
        for index in range(REGISTER_COUNT):
            value = self.read(index)
            if nonzero_only and value == 0:
                continue
            result[index] = value
        return result

    def reset(self) -> None:
        """Clear every register to zero."""

        self._registers = [0] * REGISTER_COUNT

    def __len__(self) -> int:
        return REGISTER_COUNT
