"""Exception hierarchy for the TinyGPU simulator.

Every error that can be triggered by a malformed program or an invalid
external API call is represented by a dedicated exception type.  The
simulator never silently ignores these conditions, which keeps the Python
implementation a useful behavioural specification for the future RTL.
"""

from __future__ import annotations


class TinyGPUError(Exception):
    """Base class for all TinyGPU errors."""


class RegisterIndexError(TinyGPUError):
    """Raised when a register index outside ``0..15`` is used."""


class VectorIndexError(TinyGPUError):
    """Raised when a vector register index outside ``0..15`` is used."""


class LaneIndexError(TinyGPUError):
    """Raised when a SIMD lane index outside ``0..3`` is used."""


class MemoryError_(TinyGPUError):
    """Base class for memory related errors.

    The trailing underscore avoids shadowing the builtin :class:`MemoryError`.
    """


class AddressOutOfRangeError(MemoryError_):
    """Raised when a byte address falls outside the 64 KiB address space."""


class UnalignedAccessError(MemoryError_):
    """Raised when a 32-bit access is not 4-byte aligned."""


class CoreIndexError(TinyGPUError):
    """Raised when a core index is outside the machine configuration."""


class BarrierWaitError(TinyGPUError):
    """Raised when a core waiting at ``BAR`` is stepped directly."""


class DivideByZeroError(TinyGPUError):
    """Raised by the ALU for a division by zero."""


class IllegalOpcodeError(TinyGPUError, ValueError):
    """Raised when an instruction word contains an unknown opcode."""


class IllegalInstructionError(TinyGPUError, ValueError):
    """Raised when instruction fields are invalid for the selected format."""


class ProgramCounterError(TinyGPUError):
    """Raised when the program counter leaves the loaded program."""


class MaxStepsExceededError(TinyGPUError):
    """Raised when ``run()`` reaches its execution budget without halting."""


class ExecutionHaltedError(TinyGPUError):
    """Raised when stepping a core that has already executed HALT."""


class EmptyProgramError(TinyGPUError):
    """Raised when an empty program is loaded."""


class AssemblerError(TinyGPUError, ValueError):
    """Raised for syntax or label errors in assembly source."""

    def __init__(self, message: str, line: int | None = None) -> None:
        self.line = line
        if line is not None:
            message = f"line {line}: {message}"
        super().__init__(message)
