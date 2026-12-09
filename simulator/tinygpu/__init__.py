"""TinyGPU v0.1 — software functional simulator for a custom GPGPU ISA."""

from __future__ import annotations

from .alu import ALU
from .assembler import Assembler, assemble
from .core import Core, MemoryAccess, TraceEntry
from .exceptions import (
    AddressOutOfRangeError,
    AssemblerError,
    DivideByZeroError,
    EmptyProgramError,
    ExecutionHaltedError,
    IllegalInstructionError,
    IllegalOpcodeError,
    MaxStepsExceededError,
    MemoryError_,
    ProgramCounterError,
    RegisterIndexError,
    TinyGPUError,
    UnalignedAccessError,
)
from .gpu import TinyGPU
from .instruction import Format, Instruction, Opcode, format_instruction
from .memory import MEMORY_SIZE, Memory
from .registers import REGISTER_COUNT, RegisterFile

__version__ = "0.1.0"

__all__ = [
    "ALU",
    "AddressOutOfRangeError",
    "Assembler",
    "AssemblerError",
    "Core",
    "DivideByZeroError",
    "EmptyProgramError",
    "ExecutionHaltedError",
    "Format",
    "IllegalInstructionError",
    "IllegalOpcodeError",
    "Instruction",
    "MEMORY_SIZE",
    "MaxStepsExceededError",
    "Memory",
    "MemoryAccess",
    "MemoryError_",
    "Opcode",
    "ProgramCounterError",
    "REGISTER_COUNT",
    "RegisterFile",
    "RegisterIndexError",
    "TinyGPU",
    "TinyGPUError",
    "TraceEntry",
    "UnalignedAccessError",
    "assemble",
    "format_instruction",
]
