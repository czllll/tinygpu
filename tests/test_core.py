"""Unit tests for the TinyGPU control core."""

from __future__ import annotations

import pytest
from tinygpu.assembler import assemble
from tinygpu.core import Core
from tinygpu.exceptions import (
    AddressOutOfRangeError,
    BarrierWaitError,
    DivideByZeroError,
    EmptyProgramError,
    ExecutionHaltedError,
    IllegalOpcodeError,
    MaxStepsExceededError,
    ProgramCounterError,
    UnalignedAccessError,
)
from tinygpu.instruction import Instruction, Opcode


def test_load_and_step_updates_pc_and_registers() -> None:
    core = Core()
    core.load_program(assemble("LI R1, 5\nADDI R1, R1, 2\nHALT"))
    assert core.pc == 0
    assert core.step_count == 0

    executed = core.step()
    assert executed.opcode is Opcode.LI
    assert core.pc == 1
    assert core.step_count == 1
    assert core.registers.read(1) == 5

    core.step()
    assert core.pc == 2
    assert core.registers.read(1) == 7

    core.step()
    assert core.halted is True
    assert core.pc == 3
    assert core.step_count == 3

    with pytest.raises(ExecutionHaltedError):
        core.step()
    assert core.run() == 0


def test_arithmetic_instructions() -> None:
    program = assemble(
        """
        LI R1, 20
        LI R2, 6
        ADD R3, R1, R2
        SUB R4, R1, R2
        MUL R5, R1, R2
        DIV R6, R1, R2
        ADDI R7, R6, -1
        HALT
        """
    )
    core = Core()
    core.load_program(program)
    core.run()
    assert core.registers.read(3) == 26
    assert core.registers.read(4) == 14
    assert core.registers.read(5) == 120
    assert core.registers.read(6) == 3
    assert core.registers.read(7) == 2


def test_logical_and_shift_instructions() -> None:
    program = assemble(
        """
        LI R1, 0xF0
        LI R2, 0x0F
        AND R3, R1, R2
        OR R4, R1, R2
        XOR R5, R1, R2
        NOT R6, R2
        SHL R7, R1, R2
        SHR R8, R1, R2
        LI R9, 0x80000000
        LI R10, 4
        SAR R11, R9, R10
        HALT
        """
    )
    core = Core()
    core.load_program(program)
    core.run()
    assert core.registers.read(3) == 0
    assert core.registers.read(4) == 0xFF
    assert core.registers.read(5) == 0xFF
    assert core.registers.read(6) == 0xFFFF_FFF0
    assert core.registers.read(7) == (0xF0 << 15) & 0xFFFF_FFFF
    assert core.registers.read(8) == 0
    assert core.registers.read(11) == 0xF800_0000


def test_mov_and_r0_semantics() -> None:
    core = Core()
    core.load_program(assemble("LI R0, 100\nMOV R1, R0\nMOV R2, R1\nHALT"))
    core.run()
    assert core.registers.read(0) == 0
    assert core.registers.read(1) == 0
    assert core.registers.read(2) == 0


def test_conditional_branches_taken_and_not_taken() -> None:
    core = Core()
    core.load_program(
        assemble(
            """
            LI R1, 1
            LI R2, 2
            BEQ R1, R2, bad
            BNE R1, R2, good
            bad:
            LI R3, 99
            good:
            HALT
            """
        )
    )
    core.run()
    assert core.registers.read(3) == 0
    assert core.halted is True


def test_beq_uses_relative_offset_and_pc() -> None:
    core = Core()
    core.load_program(
        [
            Instruction(Opcode.BEQ, rs1=1, rs2=2, imm=2),
            Instruction(Opcode.LI, rd=3, imm=1),
            Instruction(Opcode.LI, rd=4, imm=2),
            Instruction(Opcode.HALT),
        ]
    )
    core.registers.write(1, 7)
    core.registers.write(2, 7)
    core.step()
    assert core.pc == 3
    assert core.registers.read(3) == 0
    assert core.registers.read(4) == 0


def test_jump_sets_pc() -> None:
    core = Core()
    core.load_program(
        [
            Instruction(Opcode.JMP, imm=2),
            Instruction(Opcode.LI, rd=1, imm=1),
            Instruction(Opcode.LI, rd=2, imm=2),
            Instruction(Opcode.HALT),
        ]
    )
    core.step()
    assert core.pc == 3
    core.step()
    assert core.halted is True


def test_load_store_and_memory_log() -> None:
    core = Core()
    core.load_program(
        assemble(
            """
            LI R1, 0
            LI R2, 0x11223344
            STORE R2, [R1 + 4]
            LOAD R3, [R1 + 4]
            HALT
            """
        )
    )
    steps = core.run()
    assert steps == 6
    assert len(core.program) == 6
    assert core.registers.read(3) == 0x1122_3344
    assert core.memory.read_u32(4) == 0x1122_3344
    assert [access.kind for access in core.memory_log] == ["write", "read"]
    assert core.memory_log[0].address == 4
    assert core.memory_log[0].value == 0x1122_3344
    assert core.memory_log[1].value == 0x1122_3344
    assert core.memory_accesses(1, 1)[0].kind == "read"


def test_preloaded_memory_is_preserved_by_load_program() -> None:
    core = Core()
    core.memory.write_u32(0x100, 1234)
    core.load_program(assemble("LI R1, 0x100\nLOAD R2, [R1]\nHALT"))
    core.run()
    assert core.registers.read(2) == 1234


def test_unaligned_memory_access_raises() -> None:
    core = Core()
    core.load_program(assemble("LI R1, 2\nLOAD R2, [R1]\nHALT"))
    with pytest.raises(UnalignedAccessError):
        core.run()


def test_out_of_range_memory_access_raises() -> None:
    core = Core()
    core.load_program(assemble("LI R1, 65536\nLOAD R2, [R1]\nHALT"))
    with pytest.raises(AddressOutOfRangeError):
        core.run()


def test_max_steps_guard() -> None:
    core = Core()
    core.load_program([Instruction(Opcode.JMP, imm=-1)])
    with pytest.raises(MaxStepsExceededError):
        core.run(max_steps=10)
    assert core.step_count == 10
    with pytest.raises(ValueError):
        core.run(max_steps=0)


def test_program_counter_leaving_program_raises() -> None:
    core = Core()
    core.load_program([Instruction(Opcode.JMP, imm=10), Instruction(Opcode.HALT)])
    with pytest.raises(ProgramCounterError):
        core.run()
    assert core.step_count == 1


def test_empty_program_rejected() -> None:
    core = Core()
    with pytest.raises(EmptyProgramError):
        core.load_program([])
    with pytest.raises(EmptyProgramError):
        core.step()


def test_load_encoded_words() -> None:
    instructions = assemble("LI R1, 9\nMUL R2, R1, R1\nHALT")
    core = Core()
    core.load_program([instruction.encode() for instruction in instructions])
    assert core.program == tuple(instructions)
    core.run()
    assert core.registers.read(2) == 81


def test_load_rejects_invalid_word() -> None:
    core = Core()
    with pytest.raises(IllegalOpcodeError):
        core.load_program([0x3F << 26])
    with pytest.raises(TypeError):
        core.load_program(["HALT"])  # type: ignore[list-item]


def test_division_by_zero_propagates() -> None:
    core = Core()
    core.load_program(assemble("LI R1, 10\nLI R2, 0\nDIV R3, R1, R2\nHALT"))
    with pytest.raises(DivideByZeroError):
        core.run()


def test_restart_and_reset() -> None:
    core = Core()
    core.load_program(assemble("LI R1, 1\nHALT"))
    core.run()
    core.memory.write_u32(0, 42)
    core.restart()
    assert core.pc == 0
    assert core.halted is False
    assert core.step_count == 0
    assert core.registers.read(1) == 1
    assert core.memory.read_u32(0) == 42

    core.reset()
    assert core.registers.read(1) == 0
    assert core.memory.read_u32(0) == 0
    assert core.program  # program is preserved

    core.reset(clear_program=True)
    assert core.program == ()
    with pytest.raises(EmptyProgramError):
        core.step()


def test_trace_and_current_instruction() -> None:
    core = Core()
    core.load_program(assemble("LI R1, 1\nHALT"))
    core.run()
    assert core.current_instruction is not None
    assert core.current_instruction.opcode is Opcode.HALT
    assert core.dump_trace() == ["[0000] LI R1, 1", "[0001] HALT"]


def test_vector_arithmetic_instructions() -> None:
    core = Core()
    core.load_program(
        assemble(
            """
            VLI V1, 10
            VLI V2, 3
            VADD V3, V1, V2
            VSUB V4, V1, V2
            VMUL V5, V1, V2
            VDIV V6, V1, V2
            VAND V7, V1, V2
            VOR V8, V1, V2
            VXOR V9, V1, V2
            VNOT V10, V2
            VSHL V11, V1, V2
            VSHR V12, V1, V2
            VLI V13, -8
            VSAR V14, V13, V2
            HALT
            """
        )
    )
    core.run()
    assert core.vectors.read(3) == (13, 13, 13, 13)
    assert core.vectors.read(4) == (7, 7, 7, 7)
    assert core.vectors.read(5) == (30, 30, 30, 30)
    assert core.vectors.read(6) == (3, 3, 3, 3)
    assert core.vectors.read(7) == (2, 2, 2, 2)
    assert core.vectors.read(8) == (11, 11, 11, 11)
    assert core.vectors.read(9) == (9, 9, 9, 9)
    assert core.vectors.read(10) == (0xFFFF_FFFC,) * 4
    assert core.vectors.read(11) == (80, 80, 80, 80)
    assert core.vectors.read(12) == (1, 1, 1, 1)
    assert core.vectors.read(14) == (0xFFFF_FFFF,) * 4


def test_vector_scalar_bridge_and_moves() -> None:
    core = Core()
    core.load_program(
        assemble(
            """
            VLI V1, 7
            LI R1, 42
            VINSERT V1, R1, 2
            VEXTRACT R2, V1, 2
            VEXTRACT R3, V1, 1
            VBCAST V2, R1
            VMOV V3, V1
            VLI V0, 5
            HALT
            """
        )
    )
    core.run()
    assert core.vectors.read(1) == (7, 7, 42, 7)
    assert core.vectors.read(2) == (42, 42, 42, 42)
    assert core.vectors.read(3) == (7, 7, 42, 7)
    assert core.vectors.read(0) == (5, 5, 5, 5)
    assert core.registers.read(2) == 42
    assert core.registers.read(3) == 7


def test_vector_load_store_and_memory_log() -> None:
    core = Core()
    core.load_program(
        assemble(
            """
            LI R1, 0
            VLI V1, 11
            VSTORE V1, [R1]
            VLI V2, 0
            VLOAD V2, [R1]
            HALT
            """
        )
    )
    core.run()
    assert core.vectors.read(2) == (11, 11, 11, 11)
    assert core.memory.read_u32x4(0) == (11, 11, 11, 11)
    assert len(core.memory_log) == 8
    assert [access.kind for access in core.memory_log[:4]] == ["write"] * 4
    assert [access.kind for access in core.memory_log[4:]] == ["read"] * 4
    assert [access.address for access in core.memory_log[:4]] == [0, 4, 8, 12]


def test_vector_load_requires_16_byte_alignment() -> None:
    core = Core()
    core.load_program(assemble("LI R1, 4\nVLOAD V1, [R1]\nHALT"))
    with pytest.raises(UnalignedAccessError):
        core.run()


def test_vector_load_out_of_range() -> None:
    core = Core()
    core.load_program(assemble("LI R1, 65536\nVLOAD V1, [R1]\nHALT"))
    with pytest.raises(AddressOutOfRangeError):
        core.run()


def test_vector_division_by_zero_propagates() -> None:
    core = Core()
    core.load_program(assemble("VLI V1, 1\nVLI V2, 0\nVDIV V3, V1, V2\nHALT"))
    with pytest.raises(DivideByZeroError):
        core.run()
    assert core.vectors.read(3) == (0, 0, 0, 0)


def test_reset_clears_vectors_but_restart_preserves_them() -> None:
    core = Core()
    core.load_program(assemble("HALT"))
    core.vectors.write(1, [1, 2, 3, 4])
    core.restart()
    assert core.vectors.read(1) == (1, 2, 3, 4)
    core.reset()
    assert core.vectors.read(1) == (0, 0, 0, 0)
    assert core.snapshot_vectors(nonzero_only=True) == {}


def test_csrr_reads_core_id_and_count() -> None:
    core = Core(core_id=2, core_count=4)
    core.load_program(assemble("CSRR R1, CORE_ID\nCSRR R2, NCORES\nHALT"))
    core.run()
    assert core.registers.read(1) == 2
    assert core.registers.read(2) == 4


def test_single_core_barrier_is_a_no_op() -> None:
    core = Core()
    core.load_program(assemble("LI R1, 1\nBAR\nADDI R1, R1, 1\nHALT"))
    assert core.run() == 4
    assert core.registers.read(1) == 2
    assert core.barrier_waiting is False


def test_multicore_barrier_waits_and_releases() -> None:
    core = Core(core_id=1, core_count=2)
    core.load_program(assemble("LI R1, 7\nBAR\nADDI R1, R1, 1\nHALT"))
    core.step()
    instruction = core.step()
    assert instruction.opcode is Opcode.BAR
    assert core.barrier_waiting is True
    assert core.pc == 1
    assert core.step_count == 2

    with pytest.raises(BarrierWaitError):
        core.step()

    core.release_barrier()
    assert core.barrier_waiting is False
    assert core.pc == 2
    core.step()
    assert core.registers.read(1) == 8


def test_restart_and_reset_clear_barrier_wait() -> None:
    core = Core(core_id=0, core_count=2)
    core.load_program(assemble("BAR\nHALT"))
    core.step()
    assert core.barrier_waiting is True
    core.restart()
    assert core.barrier_waiting is False
    core.step()
    assert core.barrier_waiting is True
    core.reset()
    assert core.barrier_waiting is False
    assert core.pc == 0


def test_core_validation() -> None:
    with pytest.raises(ValueError):
        Core(core_count=0)
    with pytest.raises(ValueError):
        Core(core_id=2, core_count=2)
    with pytest.raises(TypeError):
        Core(core_id=True, core_count=2)
    with pytest.raises(BarrierWaitError):
        Core().release_barrier()
