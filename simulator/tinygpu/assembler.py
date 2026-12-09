"""A small two-pass assembler for TinyGPU assembly source.

Supported syntax::

    # comment or ; comment
    label:
    label: LI R1, 0x10
    ADD R3, R1, R2
    ADDI R1, R1, 1
    LOAD R3, [R1 + 4]
    STORE R3, [R1 - 4]
    JMP end
    BEQ R1, R2, loop
    BNE R1, R0, 4
    HALT

Immediates may be decimal or hexadecimal (with an optional sign).  Jump and
branch offsets are expressed in instructions, relative to the instruction
after the branch.  Numeric offsets are passed through unchanged; labels are
resolved to the equivalent offset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .exceptions import AssemblerError, IllegalInstructionError
from .instruction import CSR, IMMEDIATE_MAX, IMMEDIATE_MIN, Instruction, Opcode
from .vector import LANE_COUNT

_LABEL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:")
_REGISTER_RE = re.compile(r"^[Rr](\d{1,2})$")
_VECTOR_REGISTER_RE = re.compile(r"^[Vv](\d{1,2})$")
_INT_RE = re.compile(r"^[+-]?(?:0[xX][0-9a-fA-F]+|\d+)$")
_MEMORY_BRACKET_RE = re.compile(
    r"^\[\s*[Rr](?P<base>\d{1,2})\s*"
    r"(?:(?P<sign>[+-])\s*(?P<offset>0[xX][0-9a-fA-F]+|\d+))?\s*\]$"
)
_MEMORY_BARE_RE = re.compile(
    r"^[Rr](?P<base>\d{1,2})\s*"
    r"(?:(?P<sign>[+-])\s*(?P<offset>0[xX][0-9a-fA-F]+|\d+))?$"
)
_MEMORY_PREFIX_RE = re.compile(
    r"^(?P<offset>0[xX][0-9a-fA-F]+|\d+)\s*\(\s*[Rr](?P<base>\d{1,2})\s*\)$"
)

_TWO_REGISTER = {"MOV", "NOT"}
_THREE_REGISTER = {"ADD", "SUB", "MUL", "DIV", "AND", "OR", "XOR", "SHL", "SHR", "SAR"}
_MEMORY = {"LOAD", "STORE"}
_BRANCH = {"BEQ", "BNE"}
_VECTOR_TWO_REGISTER = {"VMOV", "VNOT"}
_VECTOR_THREE_REGISTER = {
    "VADD",
    "VSUB",
    "VMUL",
    "VDIV",
    "VAND",
    "VOR",
    "VXOR",
    "VSHL",
    "VSHR",
    "VSAR",
}
_VECTOR_MEMORY = {"VLOAD", "VSTORE"}
_VECTOR_LANE = {"VEXTRACT", "VINSERT"}
_CONTROL = {"CSRR", "BAR"}
_ALL_MNEMONICS = (
    _TWO_REGISTER
    | _THREE_REGISTER
    | _MEMORY
    | _BRANCH
    | _VECTOR_TWO_REGISTER
    | _VECTOR_THREE_REGISTER
    | _VECTOR_MEMORY
    | _VECTOR_LANE
    | _CONTROL
    | {"LI", "LUI", "ADDI", "JMP", "HALT", "VLI", "VBCAST"}
)

_CSR_NAMES = {
    "CORE_ID": CSR.CORE_ID,
    "COREID": CSR.CORE_ID,
    "CORE_COUNT": CSR.CORE_COUNT,
    "NCORES": CSR.CORE_COUNT,
}


@dataclass(slots=True)
class _RawInstruction:
    line: int
    mnemonic: str
    operands: list[str]
    index: int


def _strip_comment(line: str) -> str:
    positions = [position for marker in ("#", ";") if (position := line.find(marker)) >= 0]
    if positions:
        return line[: min(positions)]
    return line


def _split_operands(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    operands = [part.strip() for part in text.split(",")]
    if any(not part for part in operands):
        raise AssemblerError("empty operand")
    return operands


def _parse_int(token: str, line: int) -> int:
    token = token.strip()
    if not _INT_RE.fullmatch(token):
        raise AssemblerError(f"invalid integer literal '{token}'", line)
    try:
        return int(token, 0)
    except ValueError as exc:
        raise AssemblerError(f"invalid integer literal '{token}'", line) from exc


def _parse_lui_immediate(token: str, line: int) -> int:
    """Parse a LUI upper-immediate, accepting raw 18-bit bit patterns."""

    value = _parse_int(token, line)
    if IMMEDIATE_MAX < value <= 0x3FFFF:
        value -= 1 << 18
    return value


def _parse_register(token: str, line: int) -> int:
    match = _REGISTER_RE.fullmatch(token.strip())
    if match is None:
        raise AssemblerError(f"invalid register '{token}'", line)
    index = int(match.group(1))
    if index >= 16:
        raise AssemblerError(f"register index out of range: {token}", line)
    return index


def _parse_vregister(token: str, line: int) -> int:
    match = _VECTOR_REGISTER_RE.fullmatch(token.strip())
    if match is None:
        raise AssemblerError(f"invalid vector register '{token}'", line)
    index = int(match.group(1))
    if index >= 16:
        raise AssemblerError(f"vector register index out of range: {token}", line)
    return index


def _parse_csr(token: str, line: int) -> int:
    text = token.strip().upper()
    if text in _CSR_NAMES:
        return int(_CSR_NAMES[text])
    try:
        value = int(text, 0)
    except ValueError as exc:
        raise AssemblerError(f"unknown control register '{token}'", line) from exc
    if value not in {int(member) for member in CSR}:
        raise AssemblerError(f"unknown control register '{token}'", line)
    return value


def _parse_lane(token: str, line: int) -> int:
    lane = _parse_int(token, line)
    if not 0 <= lane < LANE_COUNT:
        raise AssemblerError(f"lane index {lane} out of range (expected 0..{LANE_COUNT - 1})", line)
    return lane


def _parse_memory_operand(token: str, line: int) -> tuple[int, int]:
    text = token.strip()
    bracket = _MEMORY_BRACKET_RE.fullmatch(text)
    if bracket is not None:
        base = int(bracket.group("base"))
        offset_text = bracket.group("offset")
        offset = 0
        if offset_text is not None:
            offset = int(offset_text, 0)
            if bracket.group("sign") == "-":
                offset = -offset
        if base >= 16:
            raise AssemblerError(f"base register out of range: {token}", line)
        return base, offset

    bare = _MEMORY_BARE_RE.fullmatch(text)
    if bare is not None:
        base = int(bare.group("base"))
        offset_text = bare.group("offset")
        offset = 0
        if offset_text is not None:
            offset = int(offset_text, 0)
            if bare.group("sign") == "-":
                offset = -offset
        if base >= 16:
            raise AssemblerError(f"base register out of range: {token}", line)
        return base, offset

    prefix = _MEMORY_PREFIX_RE.fullmatch(text)
    if prefix is not None:
        base = int(prefix.group("base"))
        offset = int(prefix.group("offset"), 0)
        if base >= 16:
            raise AssemblerError(f"base register out of range: {token}", line)
        return base, offset

    raise AssemblerError(f"invalid memory operand '{token}'", line)


def _make_instruction(instruction: Instruction, line: int) -> Instruction:
    """Construct an instruction, converting field errors to assembler errors."""

    try:
        # Reconstruct to force validation and attach the source line to errors.
        return Instruction(
            instruction.opcode,
            rd=instruction.rd,
            rs1=instruction.rs1,
            rs2=instruction.rs2,
            imm=instruction.imm,
        )
    except IllegalInstructionError as exc:
        raise AssemblerError(str(exc), line) from exc


class Assembler:
    """Two-pass TinyGPU assembler."""

    def assemble(self, source: str) -> list[Instruction]:
        """Assemble ``source`` text into a list of instructions."""

        lines = source.splitlines()
        raw_instructions: list[_RawInstruction] = []
        labels: dict[str, int] = {}
        program_index = 0

        for line_number, original in enumerate(lines, start=1):
            text = _strip_comment(original).strip()
            if not text:
                continue

            while True:
                label_match = _LABEL_RE.match(text)
                if label_match is None:
                    break
                label = label_match.group(1)
                if label in labels:
                    raise AssemblerError(f"duplicate label '{label}'", line_number)
                labels[label] = program_index
                text = text[label_match.end() :].strip()
                if not text:
                    break

            if not text:
                continue

            parts = text.split(None, 1)
            mnemonic = parts[0].upper()
            if mnemonic not in _ALL_MNEMONICS:
                raise AssemblerError(f"unknown mnemonic '{parts[0]}'", line_number)
            operand_text = parts[1] if len(parts) > 1 else ""
            try:
                operands = _split_operands(operand_text)
            except AssemblerError as exc:
                raise AssemblerError(str(exc), line_number) from exc
            raw = _RawInstruction(
                line=line_number,
                mnemonic=mnemonic,
                operands=operands,
                index=program_index,
            )
            raw_instructions.append(raw)
            # ``LI`` with a value that does not fit the 18-bit immediate is
            # expanded to LUI + ADDI, so labels count expanded instructions.
            program_index += self._instruction_slots(raw)

        program: list[Instruction] = []
        for raw in raw_instructions:
            try:
                if raw.mnemonic == "LI":
                    program.extend(self._assemble_li(raw))
                else:
                    program.append(self._assemble_one(raw, labels))
            except IllegalInstructionError as exc:
                raise AssemblerError(str(exc), raw.line) from exc
        return program

    def assemble_file(self, path: str | Path) -> list[Instruction]:
        """Read and assemble an assembly file."""

        return self.assemble(Path(path).read_text(encoding="utf-8"))

    @staticmethod
    def _instruction_slots(raw: _RawInstruction) -> int:
        """Return how many encoded instructions a source line expands to."""

        if raw.mnemonic != "LI" or len(raw.operands) != 2:
            return 1
        try:
            imm = _parse_int(raw.operands[1], raw.line)
        except AssemblerError:
            return 1
        if IMMEDIATE_MIN <= imm <= IMMEDIATE_MAX:
            return 1
        if -(1 << 31) <= imm <= 0xFFFF_FFFF:
            return 2
        return 1

    def _assemble_li(self, raw: _RawInstruction) -> list[Instruction]:
        """Assemble ``LI``, expanding values beyond 18 bits to LUI + ADDI."""

        line = raw.line
        self._expect(raw.operands, 2, "LI", line)
        rd = _parse_register(raw.operands[0], line)
        imm = _parse_int(raw.operands[1], line)
        if not -(1 << 31) <= imm <= 0xFFFF_FFFF:
            raise AssemblerError(f"immediate {imm} does not fit in a 32-bit register", line)
        if IMMEDIATE_MIN <= imm <= IMMEDIATE_MAX:
            return [_make_instruction(Instruction(Opcode.LI, rd=rd, imm=imm), line)]

        value = imm & 0xFFFF_FFFF
        upper = (value >> 14) & 0x3FFFF
        lower = value & 0x3FFF
        if upper > IMMEDIATE_MAX:
            upper -= 1 << 18
        return [
            _make_instruction(Instruction(Opcode.LUI, rd=rd, imm=upper), line),
            _make_instruction(Instruction(Opcode.ADDI, rd=rd, rs1=rd, imm=lower), line),
        ]

    # ------------------------------------------------------------------
    # Second pass helpers
    # ------------------------------------------------------------------
    def _assemble_one(self, raw: _RawInstruction, labels: dict[str, int]) -> Instruction:
        line = raw.line
        mnemonic = raw.mnemonic
        operands = raw.operands

        if mnemonic in ("HALT", "BAR"):
            self._expect(operands, 0, mnemonic, line)
            return _make_instruction(Instruction(Opcode[mnemonic]), line)

        if mnemonic == "CSRR":
            self._expect(operands, 2, mnemonic, line)
            rd = _parse_register(operands[0], line)
            csr = _parse_csr(operands[1], line)
            return _make_instruction(Instruction(Opcode.CSRR, rd=rd, imm=csr), line)

        if mnemonic in _TWO_REGISTER:
            self._expect(operands, 2, mnemonic, line)
            rd = _parse_register(operands[0], line)
            rs1 = _parse_register(operands[1], line)
            return _make_instruction(Instruction(Opcode[mnemonic], rd=rd, rs1=rs1), line)

        if mnemonic == "LUI":
            self._expect(operands, 2, mnemonic, line)
            rd = _parse_register(operands[0], line)
            imm = _parse_lui_immediate(operands[1], line)
            return _make_instruction(Instruction(Opcode.LUI, rd=rd, imm=imm), line)

        if mnemonic == "ADDI":
            self._expect(operands, 3, mnemonic, line)
            rd = _parse_register(operands[0], line)
            rs1 = _parse_register(operands[1], line)
            imm = _parse_int(operands[2], line)
            return _make_instruction(Instruction(Opcode.ADDI, rd=rd, rs1=rs1, imm=imm), line)

        if mnemonic in _THREE_REGISTER:
            self._expect(operands, 3, mnemonic, line)
            rd = _parse_register(operands[0], line)
            rs1 = _parse_register(operands[1], line)
            rs2 = _parse_register(operands[2], line)
            return _make_instruction(Instruction(Opcode[mnemonic], rd=rd, rs1=rs1, rs2=rs2), line)

        if mnemonic in _MEMORY:
            self._expect(operands, 2, mnemonic, line)
            rd = _parse_register(operands[0], line)
            base, offset = _parse_memory_operand(operands[1], line)
            return _make_instruction(
                Instruction(Opcode[mnemonic], rd=rd, rs1=base, imm=offset), line
            )

        if mnemonic == "VLI":
            self._expect(operands, 2, mnemonic, line)
            vd = _parse_vregister(operands[0], line)
            imm = _parse_int(operands[1], line)
            return _make_instruction(Instruction(Opcode.VLI, rd=vd, imm=imm), line)

        if mnemonic == "VBCAST":
            self._expect(operands, 2, mnemonic, line)
            vd = _parse_vregister(operands[0], line)
            rs1 = _parse_register(operands[1], line)
            return _make_instruction(Instruction(Opcode.VBCAST, rd=vd, rs1=rs1), line)

        if mnemonic in _VECTOR_TWO_REGISTER:
            self._expect(operands, 2, mnemonic, line)
            vd = _parse_vregister(operands[0], line)
            vs1 = _parse_vregister(operands[1], line)
            return _make_instruction(Instruction(Opcode[mnemonic], rd=vd, rs1=vs1), line)

        if mnemonic in _VECTOR_THREE_REGISTER:
            self._expect(operands, 3, mnemonic, line)
            vd = _parse_vregister(operands[0], line)
            vs1 = _parse_vregister(operands[1], line)
            vs2 = _parse_vregister(operands[2], line)
            return _make_instruction(Instruction(Opcode[mnemonic], rd=vd, rs1=vs1, rs2=vs2), line)

        if mnemonic in _VECTOR_MEMORY:
            self._expect(operands, 2, mnemonic, line)
            vd = _parse_vregister(operands[0], line)
            base, offset = _parse_memory_operand(operands[1], line)
            return _make_instruction(
                Instruction(Opcode[mnemonic], rd=vd, rs1=base, imm=offset), line
            )

        if mnemonic == "VEXTRACT":
            self._expect(operands, 3, mnemonic, line)
            rd = _parse_register(operands[0], line)
            vs1 = _parse_vregister(operands[1], line)
            lane = _parse_lane(operands[2], line)
            return _make_instruction(Instruction(Opcode.VEXTRACT, rd=rd, rs1=vs1, rs2=lane), line)

        if mnemonic == "VINSERT":
            self._expect(operands, 3, mnemonic, line)
            vd = _parse_vregister(operands[0], line)
            rs1 = _parse_register(operands[1], line)
            lane = _parse_lane(operands[2], line)
            return _make_instruction(Instruction(Opcode.VINSERT, rd=vd, rs1=rs1, rs2=lane), line)

        if mnemonic == "JMP":
            self._expect(operands, 1, mnemonic, line)
            offset = self._resolve_target(operands[0], raw.index, labels, line)
            return _make_instruction(Instruction(Opcode.JMP, imm=offset), line)

        if mnemonic in _BRANCH:
            self._expect(operands, 3, mnemonic, line)
            rs1 = _parse_register(operands[0], line)
            rs2 = _parse_register(operands[1], line)
            offset = self._resolve_target(operands[2], raw.index, labels, line)
            return _make_instruction(
                Instruction(Opcode[mnemonic], rs1=rs1, rs2=rs2, imm=offset), line
            )

        raise AssemblerError(f"unsupported mnemonic '{mnemonic}'", line)  # pragma: no cover

    @staticmethod
    def _expect(operands: list[str], count: int, mnemonic: str, line: int) -> None:
        if len(operands) != count:
            raise AssemblerError(
                f"{mnemonic} expects {count} operand(s), got {len(operands)}", line
            )

    @staticmethod
    def _resolve_target(token: str, current_index: int, labels: dict[str, int], line: int) -> int:
        token = token.strip()
        if token in labels:
            return labels[token] - (current_index + 1)
        if _INT_RE.fullmatch(token):
            return int(token, 0)
        raise AssemblerError(f"unknown label or offset '{token}'", line)


def assemble(source: str) -> list[Instruction]:
    """Convenience wrapper around :class:`Assembler`."""

    return Assembler().assemble(source)
