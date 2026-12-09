"""Unit tests for instruction encoding and decoding."""

from __future__ import annotations

import pytest
from tinygpu.exceptions import IllegalInstructionError, IllegalOpcodeError
from tinygpu.instruction import (
    CSR,
    Format,
    Instruction,
    Opcode,
    format_instruction,
)

SAMPLES = [
    Instruction(Opcode.MOV, rd=1, rs1=2),
    Instruction(Opcode.LI, rd=1, imm=-5),
    Instruction(Opcode.ADD, rd=3, rs1=1, rs2=2),
    Instruction(Opcode.SUB, rd=4, rs1=5, rs2=6),
    Instruction(Opcode.MUL, rd=7, rs1=8, rs2=9),
    Instruction(Opcode.DIV, rd=10, rs1=11, rs2=12),
    Instruction(Opcode.ADDI, rd=1, rs1=2, imm=100),
    Instruction(Opcode.AND, rd=1, rs1=2, rs2=3),
    Instruction(Opcode.OR, rd=4, rs1=5, rs2=6),
    Instruction(Opcode.XOR, rd=7, rs1=8, rs2=9),
    Instruction(Opcode.NOT, rd=1, rs1=2),
    Instruction(Opcode.LUI, rd=1, imm=-131072),
    Instruction(Opcode.SHL, rd=1, rs1=2, rs2=3),
    Instruction(Opcode.SHR, rd=4, rs1=5, rs2=6),
    Instruction(Opcode.SAR, rd=7, rs1=8, rs2=9),
    Instruction(Opcode.LOAD, rd=1, rs1=2, imm=16),
    Instruction(Opcode.LOAD, rd=1, rs1=2, imm=-16),
    Instruction(Opcode.STORE, rd=3, rs1=4, imm=8),
    Instruction(Opcode.JMP, imm=-3),
    Instruction(Opcode.BEQ, rs1=1, rs2=2, imm=7),
    Instruction(Opcode.BNE, rs1=3, rs2=4, imm=-7),
    Instruction(Opcode.HALT),
    Instruction(Opcode.VMOV, rd=1, rs1=2),
    Instruction(Opcode.VLI, rd=1, imm=-5),
    Instruction(Opcode.VADD, rd=3, rs1=1, rs2=2),
    Instruction(Opcode.VSUB, rd=4, rs1=5, rs2=6),
    Instruction(Opcode.VMUL, rd=7, rs1=8, rs2=9),
    Instruction(Opcode.VDIV, rd=10, rs1=11, rs2=12),
    Instruction(Opcode.VAND, rd=1, rs1=2, rs2=3),
    Instruction(Opcode.VOR, rd=4, rs1=5, rs2=6),
    Instruction(Opcode.VXOR, rd=7, rs1=8, rs2=9),
    Instruction(Opcode.VNOT, rd=1, rs1=2),
    Instruction(Opcode.VSHL, rd=1, rs1=2, rs2=3),
    Instruction(Opcode.VSHR, rd=4, rs1=5, rs2=6),
    Instruction(Opcode.VSAR, rd=7, rs1=8, rs2=9),
    Instruction(Opcode.VBCAST, rd=1, rs1=2),
    Instruction(Opcode.VEXTRACT, rd=1, rs1=2, rs2=3),
    Instruction(Opcode.VINSERT, rd=1, rs1=2, rs2=3),
    Instruction(Opcode.VLOAD, rd=1, rs1=2, imm=16),
    Instruction(Opcode.VSTORE, rd=3, rs1=4, imm=-16),
    Instruction(Opcode.CSRR, rd=1, imm=CSR.CORE_ID),
    Instruction(Opcode.CSRR, rd=2, imm=CSR.CORE_COUNT),
    Instruction(Opcode.BAR),
]


@pytest.mark.parametrize("instruction", SAMPLES)
def test_encode_decode_roundtrip(instruction: Instruction) -> None:
    word = instruction.encode()
    assert 0 <= word <= 0xFFFF_FFFF
    decoded = Instruction.decode(word)
    assert decoded == instruction
    assert decoded.encode() == word
    assert Instruction.from_word(word) == instruction
    assert instruction.to_word() == word


def test_roundtrip_through_word_list() -> None:
    words = [instruction.encode() for instruction in SAMPLES]
    decoded = [Instruction.decode(word) for word in words]
    assert decoded == SAMPLES


def test_format_assignment() -> None:
    assert Instruction(Opcode.ADD, rd=1, rs1=2, rs2=3).format is Format.R
    assert Instruction(Opcode.LI, rd=1, imm=1).format is Format.I
    assert Instruction(Opcode.LUI, rd=1, imm=1).format is Format.I
    assert Instruction(Opcode.LOAD, rd=1, rs1=2).format is Format.M
    assert Instruction(Opcode.BEQ, rs1=1, rs2=2, imm=1).format is Format.B
    assert Instruction(Opcode.HALT).format is Format.NONE
    assert Instruction(Opcode.VADD, rd=1, rs1=2, rs2=3).format is Format.R
    assert Instruction(Opcode.VLI, rd=1, imm=1).format is Format.I
    assert Instruction(Opcode.VLOAD, rd=1, rs1=2).format is Format.M
    assert Instruction(Opcode.VEXTRACT, rd=1, rs1=2, rs2=3).format is Format.R
    assert Instruction(Opcode.CSRR, rd=1, imm=CSR.CORE_ID).format is Format.I
    assert Instruction(Opcode.BAR).format is Format.NONE


def test_known_encodings() -> None:
    # R-Type: opcode[31:26] rd[25:22] rs1[21:18] rs2[17:14]
    assert Instruction(Opcode.ADD, rd=3, rs1=1, rs2=2).encode() == (
        (0x03 << 26) | (3 << 22) | (1 << 18) | (2 << 14)
    )
    # I-Type: opcode[31:26] rd[25:22] rs1[21:18] imm[17:0]
    assert Instruction(Opcode.LI, rd=1, imm=1).encode() == (0x02 << 26) | (1 << 22) | 1
    # B-Type: opcode[31:26] rs1[25:22] rs2[21:18] offset[17:0]
    assert Instruction(Opcode.BEQ, rs1=1, rs2=2, imm=3).encode() == (
        (0x12 << 26) | (1 << 22) | (2 << 18) | 3
    )
    # HALT has no operand bits.
    assert Instruction(Opcode.HALT).encode() == 0x14 << 26


def test_negative_immediate_sign_extension() -> None:
    word = Instruction(Opcode.LI, rd=1, imm=-1).encode()
    assert Instruction.decode(word).imm == -1
    assert Instruction.decode(word).rd == 1
    assert Instruction.decode(Instruction(Opcode.ADDI, rd=1, rs1=2, imm=-100).encode()).imm == -100
    assert Instruction.decode(Instruction(Opcode.JMP, imm=-2).encode()).imm == -2
    assert Instruction.decode(Instruction(Opcode.BNE, rs1=1, rs2=2, imm=-2).encode()).imm == -2


def test_min_and_max_immediate() -> None:
    low = Instruction(Opcode.LI, rd=1, imm=-(1 << 17))
    high = Instruction(Opcode.LI, rd=1, imm=(1 << 17) - 1)
    assert Instruction.decode(low.encode()) == low
    assert Instruction.decode(high.encode()) == high


def test_unknown_opcode_rejected() -> None:
    with pytest.raises(IllegalOpcodeError):
        Instruction.decode(0x3F << 26)
    with pytest.raises(IllegalOpcodeError):
        Instruction.decode(0)


def test_noncanonical_instruction_rejected() -> None:
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.MOV, rd=1, rs1=2, rs2=3)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.HALT, rd=1)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.LI, rd=1, rs1=2, imm=1)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.JMP, rd=1, imm=1)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.BEQ, rd=1, rs1=1, rs2=2, imm=1)


def test_invalid_fields_rejected() -> None:
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.ADD, rd=16, rs1=1, rs2=2)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.ADD, rd=-1, rs1=1, rs2=2)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.LI, rd=1, imm=1 << 17)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.LI, rd=1, imm=-(1 << 17) - 1)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.ADD, rd=1, rs1=2, rs2=3, imm=1)


def test_reserved_bits_rejected() -> None:
    add_word = Instruction(Opcode.ADD, rd=1, rs1=2, rs2=3).encode()
    with pytest.raises(IllegalInstructionError):
        Instruction.decode(add_word | 1)
    halt_word = Instruction(Opcode.HALT).encode()
    with pytest.raises(IllegalInstructionError):
        Instruction.decode(halt_word | 1)


def test_lane_field_must_be_valid() -> None:
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.VEXTRACT, rd=1, rs1=2, rs2=4)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.VINSERT, rd=1, rs1=2, rs2=15)
    with pytest.raises(IllegalInstructionError):
        word = Instruction(Opcode.VEXTRACT, rd=1, rs1=2, rs2=3).encode()
        Instruction.decode((word & ~(0xF << 14)) | (4 << 14))


def test_vector_noncanonical_instructions_rejected() -> None:
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.VMOV, rd=1, rs1=2, rs2=3)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.VBCAST, rd=1, rs1=2, rs2=3)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.VLI, rd=1, rs1=2, imm=1)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.VSTORE, rd=1, rs1=2, imm=1, rs2=3)


def test_invalid_word_type_and_range() -> None:
    with pytest.raises(IllegalInstructionError):
        Instruction.decode(-1)
    with pytest.raises(IllegalInstructionError):
        Instruction.decode(1 << 32)
    with pytest.raises(IllegalInstructionError):
        Instruction.decode("0x01")  # type: ignore[arg-type]
    with pytest.raises(IllegalOpcodeError):
        Instruction(opcode=999, rd=1)  # type: ignore[arg-type]


def test_format_instruction_text() -> None:
    assert str(Instruction(Opcode.ADD, rd=3, rs1=1, rs2=2)) == "ADD R3, R1, R2"
    assert str(Instruction(Opcode.LI, rd=1, imm=10)) == "LI R1, 10"
    assert str(Instruction(Opcode.LOAD, rd=3, rs1=1, imm=4)) == "LOAD R3, [R1 + 4]"
    assert str(Instruction(Opcode.STORE, rd=3, rs1=1, imm=-4)) == "STORE R3, [R1 - 4]"
    assert str(Instruction(Opcode.HALT)) == "HALT"
    assert format_instruction(Instruction(Opcode.BEQ, rs1=1, rs2=2, imm=3)) == "BEQ R1, R2, 3"
    assert str(Instruction(Opcode.VADD, rd=3, rs1=1, rs2=2)) == "VADD V3, V1, V2"
    assert str(Instruction(Opcode.VLI, rd=1, imm=10)) == "VLI V1, 10"
    assert str(Instruction(Opcode.VLOAD, rd=1, rs1=2, imm=16)) == "VLOAD V1, [R2 + 16]"
    assert str(Instruction(Opcode.VSTORE, rd=1, rs1=2, imm=-16)) == "VSTORE V1, [R2 - 16]"
    assert str(Instruction(Opcode.VBCAST, rd=1, rs1=2)) == "VBCAST V1, R2"
    assert str(Instruction(Opcode.VEXTRACT, rd=1, rs1=2, rs2=3)) == "VEXTRACT R1, V2, 3"
    assert str(Instruction(Opcode.VINSERT, rd=1, rs1=2, rs2=3)) == "VINSERT V1, R2, 3"
    assert str(Instruction(Opcode.VMOV, rd=1, rs1=2)) == "VMOV V1, V2"
    assert str(Instruction(Opcode.VNOT, rd=1, rs1=2)) == "VNOT V1, V2"
    assert str(Instruction(Opcode.CSRR, rd=1, imm=CSR.CORE_ID)) == "CSRR R1, CORE_ID"
    assert str(Instruction(Opcode.CSRR, rd=2, imm=CSR.CORE_COUNT)) == ("CSRR R2, CORE_COUNT")
    assert str(Instruction(Opcode.BAR)) == "BAR"


def test_unknown_control_register_rejected() -> None:
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.CSRR, rd=1, imm=2)
    word = Instruction(Opcode.CSRR, rd=1, imm=CSR.CORE_ID).encode()
    with pytest.raises(IllegalInstructionError):
        Instruction.decode((word & ~((1 << 18) - 1)) | 7)


def test_control_instruction_noncanonical_fields_rejected() -> None:
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.CSRR, rd=1, rs1=2, imm=CSR.CORE_ID)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.BAR, rd=1)
    with pytest.raises(IllegalInstructionError):
        Instruction(Opcode.BAR, imm=1)


def test_csr_values_are_stable() -> None:
    assert int(CSR.CORE_ID) == 0
    assert int(CSR.CORE_COUNT) == 1
