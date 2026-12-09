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
    LaneIndexError,
    MaxStepsExceededError,
    MemoryError_,
    ProgramCounterError,
    RegisterIndexError,
    TinyGPUError,
    UnalignedAccessError,
    VectorIndexError,
)
from .gpu import TinyGPU
from .instruction import Format, Instruction, Opcode, format_instruction
from .memory import MEMORY_SIZE, Memory
from .registers import REGISTER_COUNT, RegisterFile
from .vector import LANE_COUNT, VECTOR_COUNT, VectorRegisterFile, VectorValue

__version__ = "0.2.0"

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
    "LANE_COUNT",
    "LaneIndexError",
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
    "VECTOR_COUNT",
    "VectorIndexError",
    "VectorRegisterFile",
    "VectorValue",
    "assemble",
    "format_instruction",
]
