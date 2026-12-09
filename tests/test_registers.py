"""Unit tests for the TinyGPU register file."""

from __future__ import annotations

import pytest
from tinygpu.exceptions import RegisterIndexError
from tinygpu.registers import REGISTER_COUNT, RegisterFile


def test_register_count() -> None:
    assert REGISTER_COUNT == 16
    assert len(RegisterFile()) == 16


def test_read_write_roundtrip() -> None:
    registers = RegisterFile()
    registers.write(3, 1234)
    assert registers.read(3) == 1234
    registers.write(15, 0xDEAD_BEEF)
    assert registers.read(15) == 0xDEAD_BEEF


def test_r0_always_zero() -> None:
    registers = RegisterFile()
    registers.write(0, 123)
    assert registers.read(0) == 0
    assert registers.snapshot()[0] == 0


def test_write_truncates_to_32_bits() -> None:
    registers = RegisterFile()
    registers.write(1, 0x1_0000_0001)
    assert registers.read(1) == 1
    registers.write(1, -1)
    assert registers.read(1) == 0xFFFF_FFFF


@pytest.mark.parametrize("index", [-1, 16, 100])
def test_invalid_index_raises(index: int) -> None:
    registers = RegisterFile()
    with pytest.raises(RegisterIndexError):
        registers.read(index)
    with pytest.raises(RegisterIndexError):
        registers.write(index, 1)


@pytest.mark.parametrize("index", [True, "1", 1.5, None])
def test_non_integer_index_raises(index: object) -> None:
    registers = RegisterFile()
    with pytest.raises(RegisterIndexError):
        registers.read(index)  # type: ignore[arg-type]


def test_snapshot_and_reset() -> None:
    registers = RegisterFile()
    registers.write(1, 10)
    registers.write(2, 20)
    assert registers.snapshot() == {0: 0, 1: 10, 2: 20, **{i: 0 for i in range(3, 16)}}
    assert registers.snapshot(nonzero_only=True) == {1: 10, 2: 20}
    registers.reset()
    assert registers.snapshot(nonzero_only=True) == {}
