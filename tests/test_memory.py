"""Unit tests for the 64 KiB memory subsystem."""

from __future__ import annotations

import pytest
from tinygpu.exceptions import AddressOutOfRangeError, UnalignedAccessError
from tinygpu.memory import MEMORY_SIZE, Memory


def test_memory_size() -> None:
    assert MEMORY_SIZE == 64 * 1024
    assert len(Memory()) == 65536


def test_byte_read_write() -> None:
    memory = Memory()
    memory.write_u8(0, 0xAB)
    assert memory.read_u8(0) == 0xAB
    memory.write_u8(1, 0x1FF)
    assert memory.read_u8(1) == 0xFF


def test_word_is_little_endian() -> None:
    memory = Memory()
    memory.write_u32(0, 0x1122_3344)
    assert memory.read_u8(0) == 0x44
    assert memory.read_u8(1) == 0x33
    assert memory.read_u8(2) == 0x22
    assert memory.read_u8(3) == 0x11
    assert memory.read_u32(0) == 0x1122_3344


def test_u32_roundtrip_and_truncation() -> None:
    memory = Memory()
    memory.write_u32(4, 0x1_0000_0001)
    assert memory.read_u32(4) == 1
    memory.write_u32(8, -1)
    assert memory.read_u32(8) == 0xFFFF_FFFF


@pytest.mark.parametrize("address", [-1, MEMORY_SIZE, MEMORY_SIZE + 4])
def test_address_out_of_range(address: int) -> None:
    memory = Memory()
    with pytest.raises(AddressOutOfRangeError):
        memory.read_u8(address)
    with pytest.raises(AddressOutOfRangeError):
        memory.write_u8(address, 0)
    with pytest.raises(AddressOutOfRangeError):
        memory.read_u32(address)
    with pytest.raises(AddressOutOfRangeError):
        memory.write_u32(address, 0)


def test_u32_must_be_aligned() -> None:
    memory = Memory()
    with pytest.raises(UnalignedAccessError):
        memory.read_u32(2)
    with pytest.raises(UnalignedAccessError):
        memory.write_u32(3, 1)


def test_word_at_last_valid_address() -> None:
    memory = Memory()
    address = MEMORY_SIZE - 4
    memory.write_u32(address, 0xDEAD_BEEF)
    assert memory.read_u32(address) == 0xDEAD_BEEF


def test_byte_sequences_and_initial_data() -> None:
    memory = Memory(b"\x01\x02\x03\x04")
    assert memory.read_u32(0) == 0x0403_0201
    memory.write_bytes(4, [5, 6, 7, 8])
    assert memory.read_bytes(0, 8) == b"\x01\x02\x03\x04\x05\x06\x07\x08"
    assert memory.snapshot()[:8] == b"\x01\x02\x03\x04\x05\x06\x07\x08"


def test_byte_sequence_out_of_range() -> None:
    memory = Memory()
    with pytest.raises(AddressOutOfRangeError):
        memory.read_bytes(MEMORY_SIZE - 2, 3)
    with pytest.raises(AddressOutOfRangeError):
        memory.write_bytes(MEMORY_SIZE - 1, b"\x00\x00")


def test_reset_clears_memory() -> None:
    memory = Memory()
    memory.write_u32(0, 42)
    memory.reset()
    assert memory.read_u32(0) == 0


def test_vector_read_write_is_little_endian() -> None:
    memory = Memory()
    memory.write_u32x4(0x20, [0x1122_3344, 0x5566_7788, 9, 10])
    assert memory.read_u32x4(0x20) == (0x1122_3344, 0x5566_7788, 9, 10)
    assert memory.read_u32(0x20) == 0x1122_3344
    assert memory.read_u32(0x24) == 0x5566_7788
    assert memory.read_u8(0x20) == 0x44


def test_vector_access_requires_16_byte_alignment() -> None:
    memory = Memory()
    with pytest.raises(UnalignedAccessError):
        memory.read_u32x4(8)
    with pytest.raises(UnalignedAccessError):
        memory.write_u32x4(4, [1, 2, 3, 4])


def test_vector_access_must_fit_in_memory() -> None:
    memory = Memory()
    with pytest.raises(AddressOutOfRangeError):
        memory.read_u32x4(MEMORY_SIZE)
    with pytest.raises(AddressOutOfRangeError):
        memory.write_u32x4(MEMORY_SIZE, [1, 2, 3, 4])


def test_vector_write_requires_four_lanes() -> None:
    memory = Memory()
    with pytest.raises(ValueError):
        memory.write_u32x4(0, [1, 2, 3])
