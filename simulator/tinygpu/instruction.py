"""TinyGPU instruction set definitions, encoding, and decoding.

Instruction word layout (32 bits, most significant bit on the left)::

    R-Type   [31:26] opcode [25:22] rd   [21:18] rs1  [17:14] rs2  [13:0] reserved
    I-Type   [31:26] opcode [25:22] rd   [21:18] rs1  [17:0]  immediate
    M-Type   [31:26] opcode [25:22] rd   [21:18] base [17:0]  offset
    B-Type   [31:26] opcode [25:22] rs1  [21:18] rs2  [17:0]  offset
    N-Type   [31:26] opcode [25:0]  reserved (zero)

The PRD suggested a single I-Type for branches, but that leaves no field for
the second comparison register.  ``BEQ``/``BNE`` therefore use an additional
B-Type layout.  See ``docs/isa.md`` and ``docs/design_decisions.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum

from .exceptions import IllegalInstructionError, IllegalOpcodeError
from .vector import LANE_COUNT

WORD_BITS = 32
WORD_MASK = 0xFFFF_FFFF
OPCODE_SHIFT = 26
IMMEDIATE_BITS = 18
IMMEDIATE_MASK = (1 << IMMEDIATE_BITS) - 1
IMMEDIATE_MIN = -(1 << (IMMEDIATE_BITS - 1))
IMMEDIATE_MAX = (1 << (IMMEDIATE_BITS - 1)) - 1
REGISTER_MASK = 0xF


class Opcode(IntEnum):
    """Opcode values for the TinyGPU v0.3 ISA."""

    MOV = 0x01
    LI = 0x02
    ADD = 0x03
    SUB = 0x04
    MUL = 0x05
    DIV = 0x06
    ADDI = 0x07
    AND = 0x08
    OR = 0x09
    XOR = 0x0A
    NOT = 0x0B
    SHL = 0x0C
    SHR = 0x0D
    SAR = 0x0E
    LOAD = 0x0F
    STORE = 0x10
    JMP = 0x11
    BEQ = 0x12
    BNE = 0x13
    HALT = 0x14
    LUI = 0x15
    VMOV = 0x16
    VLI = 0x17
    VADD = 0x18
    VSUB = 0x19
    VMUL = 0x1A
    VDIV = 0x1B
    VAND = 0x1C
    VOR = 0x1D
    VXOR = 0x1E
    VNOT = 0x1F
    VSHL = 0x20
    VSHR = 0x21
    VSAR = 0x22
    VBCAST = 0x23
    VEXTRACT = 0x24
    VINSERT = 0x25
    VLOAD = 0x26
    VSTORE = 0x27
    CSRR = 0x28
    BAR = 0x29


class CSR(IntEnum):
    """Read-only control/status registers exposed by ``CSRR``."""

    CORE_ID = 0
    CORE_COUNT = 1


class Format(Enum):
    """Instruction encodings supported by the ISA."""

    R = "R"
    I = "I"  # noqa: E741 - ISA format names are intentionally single letters
    M = "M"
    B = "B"
    NONE = "NONE"


_FORMATS: dict[Opcode, Format] = {
    Opcode.MOV: Format.R,
    Opcode.LI: Format.I,
    Opcode.ADD: Format.R,
    Opcode.SUB: Format.R,
    Opcode.MUL: Format.R,
    Opcode.DIV: Format.R,
    Opcode.ADDI: Format.I,
    Opcode.AND: Format.R,
    Opcode.OR: Format.R,
    Opcode.XOR: Format.R,
    Opcode.NOT: Format.R,
    Opcode.SHL: Format.R,
    Opcode.SHR: Format.R,
    Opcode.SAR: Format.R,
    Opcode.LOAD: Format.M,
    Opcode.STORE: Format.M,
    Opcode.JMP: Format.I,
    Opcode.BEQ: Format.B,
    Opcode.BNE: Format.B,
    Opcode.HALT: Format.NONE,
    Opcode.LUI: Format.I,
    Opcode.VMOV: Format.R,
    Opcode.VLI: Format.I,
    Opcode.VADD: Format.R,
    Opcode.VSUB: Format.R,
    Opcode.VMUL: Format.R,
    Opcode.VDIV: Format.R,
    Opcode.VAND: Format.R,
    Opcode.VOR: Format.R,
    Opcode.VXOR: Format.R,
    Opcode.VNOT: Format.R,
    Opcode.VSHL: Format.R,
    Opcode.VSHR: Format.R,
    Opcode.VSAR: Format.R,
    Opcode.VBCAST: Format.R,
    Opcode.VEXTRACT: Format.R,
    Opcode.VINSERT: Format.R,
    Opcode.VLOAD: Format.M,
    Opcode.VSTORE: Format.M,
    Opcode.CSRR: Format.I,
    Opcode.BAR: Format.NONE,
}

# Opcodes whose semantics use only ``rd`` and ``rs1`` (or ``rd`` and ``imm``
# for I-Type instructions).  Unused fields must be zero in canonical form.
_RD_RS1_ONLY = {
    Opcode.MOV,
    Opcode.NOT,
    Opcode.LI,
    Opcode.LUI,
    Opcode.VMOV,
    Opcode.VNOT,
    Opcode.VBCAST,
    Opcode.VLI,
    Opcode.CSRR,
}
_RS1_RS2_ONLY = {Opcode.BEQ, Opcode.BNE}
_RD_RS1_IMM_ONLY = {Opcode.ADDI}
_NO_FIELDS = {Opcode.HALT, Opcode.BAR}
_JUMP = {Opcode.JMP}
_LANE_FIELD = {Opcode.VEXTRACT, Opcode.VINSERT}
_VECTOR_TWO_REGISTER = {Opcode.VMOV, Opcode.VNOT}
_VECTOR_BINARY = {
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
}
_VECTOR_MEMORY = {Opcode.VLOAD, Opcode.VSTORE}


def format_of(opcode: Opcode) -> Format:
    """Return the instruction format for ``opcode``."""

    try:
        return _FORMATS[opcode]
    except KeyError as exc:  # pragma: no cover - defensive
        raise IllegalOpcodeError(f"unknown opcode {opcode!r}") from exc


def _sign_extend(value: int, bits: int) -> int:
    """Sign-extend the low ``bits`` bits of ``value``."""

    mask = (1 << bits) - 1
    value &= mask
    sign = 1 << (bits - 1)
    return value - (1 << bits) if value & sign else value


def _check_register(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise IllegalInstructionError(f"{name} must be an int, got {value!r}")
    if not 0 <= value <= REGISTER_MASK:
        raise IllegalInstructionError(f"{name} out of range: {value}")
    return value


def _check_immediate(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise IllegalInstructionError(f"immediate must be an int, got {value!r}")
    if not IMMEDIATE_MIN <= value <= IMMEDIATE_MAX:
        raise IllegalInstructionError(
            f"immediate {value} out of signed {IMMEDIATE_BITS}-bit range "
            f"({IMMEDIATE_MIN}..{IMMEDIATE_MAX})"
        )
    return value


@dataclass(frozen=True, slots=True)
class Instruction:
    """A decoded TinyGPU instruction.

    Field usage depends on the format:

    * R-Type: ``rd`` destination, ``rs1``/``rs2`` sources.
    * I-Type: ``rd`` destination, ``rs1`` source, ``imm`` immediate.
      ``JMP`` uses only ``imm`` (a PC-relative offset in instructions).
    * M-Type: ``rd`` destination for ``LOAD`` or source for ``STORE``,
      ``rs1`` base address, ``imm`` signed byte offset.
    * B-Type: ``rs1``/``rs2`` compared registers, ``imm`` PC-relative offset.
    * HALT/BAR: no fields.
    * CSRR: ``rd`` destination and ``imm`` control-register selector.

    Vector instructions reuse these formats.  Their register fields name
    vector registers (``V0``–``V15``) unless the opcode explicitly moves data
    between the scalar and vector files.  ``VEXTRACT``/``VINSERT`` store the
    lane index in ``rs2``.

    Unused fields must be zero.  This keeps decoding deterministic and makes
    ``decode(encode(instruction)) == instruction`` hold for every instruction
    that can be constructed.
    """

    opcode: Opcode
    rd: int = 0
    rs1: int = 0
    rs2: int = 0
    imm: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.opcode, Opcode):
            raise IllegalOpcodeError(f"opcode must be Opcode, got {self.opcode!r}")
        fmt = format_of(self.opcode)

        for name in ("rd", "rs1", "rs2"):
            _check_register(getattr(self, name), name)

        if fmt in (Format.I, Format.M, Format.B):
            _check_immediate(self.imm)
        elif self.imm != 0:
            raise IllegalInstructionError(f"{self.opcode.name}: imm must be zero, got {self.imm}")

        used = _used_fields(self.opcode)
        for name in ("rd", "rs1", "rs2"):
            if name not in used and getattr(self, name) != 0:
                raise IllegalInstructionError(
                    f"{self.opcode.name}: unused field {name} must be zero"
                )
        if "imm" not in used and self.imm != 0:
            raise IllegalInstructionError(f"{self.opcode.name}: unused field imm must be zero")
        if self.opcode in _LANE_FIELD and not 0 <= self.rs2 < LANE_COUNT:
            raise IllegalInstructionError(
                f"{self.opcode.name}: lane must be in 0..{LANE_COUNT - 1}"
            )
        if self.opcode is Opcode.CSRR:
            try:
                CSR(self.imm)
            except ValueError as exc:
                raise IllegalInstructionError(f"CSRR: unknown control register {self.imm}") from exc

    @property
    def format(self) -> Format:
        return format_of(self.opcode)

    def encode(self) -> int:
        """Serialize this instruction to its 32-bit representation."""

        word = (int(self.opcode) & 0x3F) << OPCODE_SHIFT
        fmt = self.format
        if fmt is Format.R:
            word |= (self.rd & REGISTER_MASK) << 22
            word |= (self.rs1 & REGISTER_MASK) << 18
            word |= (self.rs2 & REGISTER_MASK) << 14
        elif fmt is Format.I or fmt is Format.M:
            word |= (self.rd & REGISTER_MASK) << 22
            word |= (self.rs1 & REGISTER_MASK) << 18
            word |= self.imm & IMMEDIATE_MASK
        elif fmt is Format.B:
            word |= (self.rs1 & REGISTER_MASK) << 22
            word |= (self.rs2 & REGISTER_MASK) << 18
            word |= self.imm & IMMEDIATE_MASK
        # Format.NONE has no extra fields.
        return word & WORD_MASK

    to_word = encode

    @classmethod
    def decode(cls, word: int) -> Instruction:
        """Decode a 32-bit instruction word."""

        if isinstance(word, bool) or not isinstance(word, int):
            raise IllegalInstructionError(f"instruction word must be an int, got {word!r}")
        if not 0 <= word <= WORD_MASK:
            raise IllegalInstructionError(f"instruction word out of 32-bit range: {word}")

        opcode_value = (word >> OPCODE_SHIFT) & 0x3F
        try:
            opcode = Opcode(opcode_value)
        except ValueError as exc:
            raise IllegalOpcodeError(f"unknown opcode 0x{opcode_value:02X}") from exc

        fmt = format_of(opcode)
        if fmt is Format.R:
            if word & 0x3FFF:
                raise IllegalInstructionError(f"{opcode.name}: reserved bits must be zero")
            return cls(
                opcode,
                rd=(word >> 22) & REGISTER_MASK,
                rs1=(word >> 18) & REGISTER_MASK,
                rs2=(word >> 14) & REGISTER_MASK,
            )
        if fmt is Format.I:
            return cls(
                opcode,
                rd=(word >> 22) & REGISTER_MASK,
                rs1=(word >> 18) & REGISTER_MASK,
                imm=_sign_extend(word, IMMEDIATE_BITS),
            )
        if fmt is Format.M:
            return cls(
                opcode,
                rd=(word >> 22) & REGISTER_MASK,
                rs1=(word >> 18) & REGISTER_MASK,
                imm=_sign_extend(word, IMMEDIATE_BITS),
            )
        if fmt is Format.B:
            return cls(
                opcode,
                rs1=(word >> 22) & REGISTER_MASK,
                rs2=(word >> 18) & REGISTER_MASK,
                imm=_sign_extend(word, IMMEDIATE_BITS),
            )
        if word & 0x03FF_FFFF:
            raise IllegalInstructionError(f"{opcode.name}: reserved bits must be zero")
        return cls(opcode)

    from_word = decode

    def __str__(self) -> str:
        return format_instruction(self)


def _used_fields(opcode: Opcode) -> set[str]:
    fmt = format_of(opcode)
    if fmt is Format.R:
        if opcode in _RD_RS1_ONLY:
            return {"rd", "rs1"}
        return {"rd", "rs1", "rs2"}
    if fmt is Format.I:
        if opcode in _JUMP:
            return {"imm"}
        if opcode in _RD_RS1_ONLY:
            return {"rd", "imm"}
        return {"rd", "rs1", "imm"}
    if fmt is Format.M:
        return {"rd", "rs1", "imm"}
    if fmt is Format.B:
        return {"rs1", "rs2", "imm"}
    return set()


def format_instruction(instruction: Instruction) -> str:
    """Render an instruction in a readable assembly-like syntax."""

    op = instruction.opcode
    name = op.name
    if op in _NO_FIELDS:
        return name
    if op in _JUMP:
        return f"{name} {instruction.imm}"
    if op in _RS1_RS2_ONLY:
        return f"{name} R{instruction.rs1}, R{instruction.rs2}, {instruction.imm}"
    if op in (Opcode.LOAD, Opcode.STORE) or op in _VECTOR_MEMORY:
        offset = instruction.imm
        if offset == 0:
            address = f"[R{instruction.rs1}]"
        elif offset > 0:
            address = f"[R{instruction.rs1} + {offset}]"
        else:
            address = f"[R{instruction.rs1} - {abs(offset)}]"
        prefix = "V" if op in _VECTOR_MEMORY else "R"
        return f"{name} {prefix}{instruction.rd}, {address}"
    if op is Opcode.CSRR:
        return f"{name} R{instruction.rd}, {CSR(instruction.imm).name}"
    if op in (Opcode.LI, Opcode.LUI):
        return f"{name} R{instruction.rd}, {instruction.imm}"
    if op is Opcode.VLI:
        return f"{name} V{instruction.rd}, {instruction.imm}"
    if op is Opcode.ADDI:
        return f"{name} R{instruction.rd}, R{instruction.rs1}, {instruction.imm}"
    if op in (Opcode.MOV, Opcode.NOT):
        return f"{name} R{instruction.rd}, R{instruction.rs1}"
    if op in _VECTOR_TWO_REGISTER:
        return f"{name} V{instruction.rd}, V{instruction.rs1}"
    if op is Opcode.VBCAST:
        return f"{name} V{instruction.rd}, R{instruction.rs1}"
    if op is Opcode.VEXTRACT:
        return f"{name} R{instruction.rd}, V{instruction.rs1}, {instruction.rs2}"
    if op is Opcode.VINSERT:
        return f"{name} V{instruction.rd}, R{instruction.rs1}, {instruction.rs2}"
    if op in _VECTOR_BINARY:
        return f"{name} V{instruction.rd}, V{instruction.rs1}, V{instruction.rs2}"
    return f"{name} R{instruction.rd}, R{instruction.rs1}, R{instruction.rs2}"
