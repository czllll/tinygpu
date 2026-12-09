"""Unit tests for the two-pass assembler."""

from __future__ import annotations

import pytest
from tinygpu.assembler import Assembler, assemble
from tinygpu.exceptions import AssemblerError
from tinygpu.instruction import CSR, Instruction, Opcode


def test_basic_program_with_comments_and_hex() -> None:
    source = """
        # leading comment
        LI R1, 10
        LI R2, 0x14   ; hexadecimal immediate
        ADD R3, R1, R2
        HALT
    """
    program = assemble(source)
    assert program == [
        Instruction(Opcode.LI, rd=1, imm=10),
        Instruction(Opcode.LI, rd=2, imm=20),
        Instruction(Opcode.ADD, rd=3, rs1=1, rs2=2),
        Instruction(Opcode.HALT),
    ]


def test_labels_and_relative_offsets() -> None:
    source = """
        LI R1, 0
    loop:
        ADDI R1, R1, 1
        LI R2, 3
        BNE R1, R2, loop
        JMP end
        LI R3, 99
    end:
        HALT
    """
    program = assemble(source)
    assert len(program) == 7
    assert program[3] == Instruction(Opcode.BNE, rs1=1, rs2=2, imm=-3)
    assert program[4] == Instruction(Opcode.JMP, imm=1)
    assert program[6] == Instruction(Opcode.HALT)


def test_forward_jump_numeric_offset() -> None:
    program = assemble("JMP 2\nLI R1, 1\nHALT")
    assert program[0] == Instruction(Opcode.JMP, imm=2)


def test_case_insensitive_mnemonics_and_registers() -> None:
    program = assemble("li r1, 5\naddi r2, r1, 1\nhalt")
    assert program[0].opcode is Opcode.LI
    assert program[0].rd == 1
    assert program[1].rd == 2


def test_negative_immediate() -> None:
    program = assemble("LI R1, -1\nADDI R2, R1, -0x10")
    assert program[0].imm == -1
    assert program[1].imm == -16


def test_memory_operand_forms() -> None:
    source = """
        LOAD R1, [R2 + 4]
        STORE R3, [R4 - 8]
        LOAD R5, R6
        LOAD R7, 12(R8)
        STORE R9, [R10]
    """
    program = assemble(source)
    assert program[0] == Instruction(Opcode.LOAD, rd=1, rs1=2, imm=4)
    assert program[1] == Instruction(Opcode.STORE, rd=3, rs1=4, imm=-8)
    assert program[2] == Instruction(Opcode.LOAD, rd=5, rs1=6, imm=0)
    assert program[3] == Instruction(Opcode.LOAD, rd=7, rs1=8, imm=12)
    assert program[4] == Instruction(Opcode.STORE, rd=9, rs1=10, imm=0)


def test_label_and_instruction_on_same_line() -> None:
    program = assemble("start: LI R1, 1\nJMP start")
    assert program[0] == Instruction(Opcode.LI, rd=1, imm=1)
    assert program[1] == Instruction(Opcode.JMP, imm=-2)


def test_blank_and_label_only_lines_do_not_consume_slots() -> None:
    program = assemble("a:\nb:\n\nLI R1, 1\nc:\nHALT")
    assert len(program) == 2
    assert program[0].opcode is Opcode.LI
    assert program[1].opcode is Opcode.HALT


def test_assemble_file(tmp_path) -> None:
    path = tmp_path / "program.asm"
    path.write_text("LI R1, 7\nHALT\n", encoding="utf-8")
    assert Assembler().assemble_file(path) == [
        Instruction(Opcode.LI, rd=1, imm=7),
        Instruction(Opcode.HALT),
    ]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("FOO R1, 2", "unknown mnemonic"),
        ("LI R1", "expects 2 operand"),
        ("ADD R1, R2", "expects 3 operand"),
        ("HALT R1", "expects 0 operand"),
        ("LI R16, 1", "register index out of range"),
        ("LI R1, 1, 2", "expects 2 operand"),
        ("LI R1, nope", "invalid integer literal"),
        ("JMP nowhere", "unknown label or offset"),
        ("LI R1, 0x100000000", "does not fit in a 32-bit register"),
        ("LOAD R1, [R2 + nope]", "invalid memory operand"),
        ("ADD R1, R2, R3\nADD R1, R2, R3\n: bad", "unknown mnemonic"),
    ],
)
def test_assembler_errors(source: str, message: str) -> None:
    with pytest.raises(AssemblerError, match=message):
        assemble(source)


def test_li_expands_to_lui_and_addi_for_32bit_values() -> None:
    program = assemble("LI R1, 0x11223344\nHALT")
    assert [instruction.opcode for instruction in program] == [
        Opcode.LUI,
        Opcode.ADDI,
        Opcode.HALT,
    ]
    assert program[0].rd == 1
    assert program[1].rd == 1
    assert program[1].rs1 == 1
    assert Instruction.decode(program[1].encode()) == program[1]


def test_lui_accepts_raw_upper_bit_pattern() -> None:
    program = assemble("LUI R2, 0x20000\nLUI R3, 0x3FFFF")
    assert program[0] == Instruction(Opcode.LUI, rd=2, imm=-131072)
    assert program[1] == Instruction(Opcode.LUI, rd=3, imm=-1)


def test_labels_account_for_li_expansion() -> None:
    program = assemble(
        """
        LI R1, 0x11223344
    target:
        HALT
        JMP target
        """
    )
    assert len(program) == 4
    assert program[2].opcode is Opcode.HALT
    assert program[3] == Instruction(Opcode.JMP, imm=-2)


def test_vector_program_assembly() -> None:
    source = """
        VLI V1, 10
        LI R1, 0
        VBCAST V2, R1
        VADD V3, V1, V2
        VMOV V4, V3
        VNOT V5, V4
        VLOAD V6, [R1]
        VSTORE V6, [R1 + 16]
        VEXTRACT R2, V6, 2
        VINSERT V6, R2, 3
        HALT
    """
    program = assemble(source)
    assert [instruction.opcode for instruction in program] == [
        Opcode.VLI,
        Opcode.LI,
        Opcode.VBCAST,
        Opcode.VADD,
        Opcode.VMOV,
        Opcode.VNOT,
        Opcode.VLOAD,
        Opcode.VSTORE,
        Opcode.VEXTRACT,
        Opcode.VINSERT,
        Opcode.HALT,
    ]
    assert program[0] == Instruction(Opcode.VLI, rd=1, imm=10)
    assert program[1] == Instruction(Opcode.LI, rd=1, imm=0)
    assert program[2] == Instruction(Opcode.VBCAST, rd=2, rs1=1)
    assert program[3] == Instruction(Opcode.VADD, rd=3, rs1=1, rs2=2)
    assert program[6] == Instruction(Opcode.VLOAD, rd=6, rs1=1, imm=0)
    assert program[7] == Instruction(Opcode.VSTORE, rd=6, rs1=1, imm=16)
    assert program[8] == Instruction(Opcode.VEXTRACT, rd=2, rs1=6, rs2=2)
    assert program[9] == Instruction(Opcode.VINSERT, rd=6, rs1=2, rs2=3)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("VADD V1, V2", "expects 3 operand"),
        ("VEXTRACT R1, V2, 4", "lane index 4 out of range"),
        ("VINSERT V1, R2, -1", "lane index -1 out of range"),
        ("VLI V16, 1", "vector register index out of range"),
        ("VADD V1, R2, V3", "invalid vector register"),
        ("VBCAST V1, V2", "invalid register"),
        ("VLOAD R1, [R2]", "invalid vector register"),
    ],
)
def test_vector_assembler_errors(source: str, message: str) -> None:
    with pytest.raises(AssemblerError, match=message):
        assemble(source)


def test_duplicate_label_error() -> None:
    with pytest.raises(AssemblerError, match="duplicate label"):
        assemble("loop:\nLI R1, 1\nloop:\nHALT")


def test_empty_operand_error() -> None:
    with pytest.raises(AssemblerError, match="empty operand"):
        assemble("ADD R1, , R2")


def test_error_reports_line_number() -> None:
    with pytest.raises(AssemblerError) as exc_info:
        assemble("LI R1, 1\nLI R2, nope\nHALT")
    assert exc_info.value.line == 2
    assert "line 2" in str(exc_info.value)


def test_control_instructions_and_csr_aliases() -> None:
    source = """
        CSRR R1, CORE_ID
        CSRR R2, NCORES
        CSRR R3, 0
        CSRR R4, core_count
        BAR
        HALT
    """
    program = assemble(source)
    assert program == [
        Instruction(Opcode.CSRR, rd=1, imm=CSR.CORE_ID),
        Instruction(Opcode.CSRR, rd=2, imm=CSR.CORE_COUNT),
        Instruction(Opcode.CSRR, rd=3, imm=CSR.CORE_ID),
        Instruction(Opcode.CSRR, rd=4, imm=CSR.CORE_COUNT),
        Instruction(Opcode.BAR),
        Instruction(Opcode.HALT),
    ]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("CSRR R1", "expects 2 operand"),
        ("CSRR R1, UNKNOWN", "unknown control register"),
        ("CSRR R1, 2", "unknown control register"),
        ("CSRR V1, CORE_ID", "invalid register"),
        ("BAR 1", "expects 0 operand"),
    ],
)
def test_control_assembler_errors(source: str, message: str) -> None:
    with pytest.raises(AssemblerError, match=message):
        assemble(source)
