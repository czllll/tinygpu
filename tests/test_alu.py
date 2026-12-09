"""Unit tests for the 32-bit ALU."""

from __future__ import annotations

import pytest
from tinygpu.alu import (
    ALU,
    add,
    and_,
    div,
    mul,
    not_,
    or_,
    sar,
    shl,
    shr,
    sub,
    to_signed,
    to_unsigned,
    xor,
)
from tinygpu.exceptions import DivideByZeroError


def test_to_signed_and_unsigned() -> None:
    assert to_unsigned(-1) == 0xFFFF_FFFF
    assert to_signed(0xFFFF_FFFF) == -1
    assert to_signed(0x8000_0000) == -(2**31)
    assert to_signed(0x7FFF_FFFF) == 2**31 - 1


def test_add_normal_and_overflow() -> None:
    assert add(1, 2) == 3
    assert add(0xFFFF_FFFF, 1) == 0
    assert add(0xFFFF_FFFF, 0xFFFF_FFFF) == 0xFFFF_FFFE


def test_sub_normal_and_negative_result() -> None:
    assert sub(10, 3) == 7
    assert sub(0, 1) == 0xFFFF_FFFF
    assert to_signed(sub(0, 1)) == -1


def test_mul_keeps_low_32_bits() -> None:
    assert mul(6, 7) == 42
    assert mul(0x1_0000, 0x1_0000) == 0
    assert mul(0xFFFF_FFFF, 2) == 0xFFFF_FFFE


def test_div_signed_truncates_toward_zero() -> None:
    assert div(20, 4) == 5
    assert to_signed(div(-20, 4)) == -5
    assert to_signed(div(20, -4)) == -5
    assert to_signed(div(-20, -4)) == 5
    assert to_signed(div(-7, 2)) == -3


def test_div_overflow_wraps() -> None:
    assert div(0x8000_0000, 0xFFFF_FFFF) == 0x8000_0000


def test_div_by_zero_raises() -> None:
    with pytest.raises(DivideByZeroError):
        div(1, 0)
    with pytest.raises(DivideByZeroError):
        ALU.div(1, 0)


def test_bitwise_operations() -> None:
    assert and_(0b1100, 0b1010) == 0b1000
    assert or_(0b1100, 0b1010) == 0b1110
    assert xor(0b1100, 0b1010) == 0b0110
    assert not_(0) == 0xFFFF_FFFF
    assert not_(0xFFFF_FFFF) == 0


def test_shifts_use_low_five_bits() -> None:
    assert shl(1, 1) == 2
    assert shl(1, 31) == 0x8000_0000
    assert shl(1, 32) == 1
    assert shr(0x8000_0000, 1) == 0x4000_0000
    assert shr(1, 33) == 0
    assert sar(0x8000_0000, 1) == 0xC000_0000
    assert sar(0xFFFF_FFFF, 4) == 0xFFFF_FFFF
    assert sar(0x7FFF_FFFF, 28) == 7


def test_alu_class_matches_functions() -> None:
    assert ALU.add(2, 3) == add(2, 3)
    assert ALU.sub(2, 3) == sub(2, 3)
    assert ALU.mul(2, 3) == mul(2, 3)
    assert ALU.div(6, 3) == div(6, 3)
    assert ALU.and_(6, 3) == and_(6, 3)
    assert ALU.or_(6, 3) == or_(6, 3)
    assert ALU.xor(6, 3) == xor(6, 3)
    assert ALU.not_(0) == not_(0)
    assert ALU.shl(6, 1) == shl(6, 1)
    assert ALU.shr(6, 1) == shr(6, 1)
    assert ALU.sar(6, 1) == sar(6, 1)
