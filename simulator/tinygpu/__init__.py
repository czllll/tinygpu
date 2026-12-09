"""TinyGPU v0.3 — multi-core scalar + SIMD functional simulator."""

from __future__ import annotations

from .alu import ALU
from .assembler import Assembler, assemble
from .core import Core, MemoryAccess, TraceEntry
from .exceptions import (
    AddressOutOfRangeError,
    AssemblerError,
    BarrierWaitError,
    CoreIndexError,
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
from .instruction import CSR, Format, Instruction, Opcode, format_instruction
from .machine import Machine, MachineMemoryAccess, MachineTraceEntry
from .memory import MEMORY_SIZE, Memory
from .registers import REGISTER_COUNT, RegisterFile
from .vector import LANE_COUNT, VECTOR_COUNT, VectorRegisterFile, VectorValue

__version__ = "0.3.0"

__all__ = [
    "ALU",
    "AddressOutOfRangeError",
    "Assembler",
    "AssemblerError",
    "BarrierWaitError",
    "CSR",
    "Core",
    "CoreIndexError",
    "DivideByZeroError",
    "EmptyProgramError",
    "ExecutionHaltedError",
    "Format",
    "IllegalInstructionError",
    "IllegalOpcodeError",
    "Instruction",
    "LANE_COUNT",
    "LaneIndexError",
    "Machine",
    "MachineMemoryAccess",
    "MachineTraceEntry",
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
