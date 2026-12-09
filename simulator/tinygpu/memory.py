"""64 KiB byte-addressable little-endian memory for TinyGPU.

The memory subsystem exposes both byte and 32-bit word accesses.  32-bit
accesses must be 4-byte aligned and fully contained in the address space.
"""

from __future__ import annotations

from collections.abc import Sequence

from .exceptions import AddressOutOfRangeError, UnalignedAccessError

MEMORY_SIZE = 64 * 1024
ADDRESS_WIDTH = 16
WORD_BYTES = 4
VECTOR_BYTES = 16
WORD_MASK = 0xFFFF_FFFF


def validate_address(address: int) -> int:
    """Validate a byte address and return it as an ``int``."""

    if isinstance(address, bool) or not isinstance(address, int):
        raise AddressOutOfRangeError(f"address must be an int, got {address!r}")
    if not 0 <= address < MEMORY_SIZE:
        raise AddressOutOfRangeError(
            f"address 0x{address:X} out of range (0..0x{MEMORY_SIZE - 1:X})"
        )
    return address


class Memory:
    """64 KiB byte-addressable memory."""

    def __init__(self, initial_data: bytes | bytearray | list[int] | None = None) -> None:
        self._data = bytearray(MEMORY_SIZE)
        if initial_data is not None:
            self.write_bytes(0, initial_data)

    @property
    def size(self) -> int:
        return MEMORY_SIZE

    def read_u8(self, address: int) -> int:
        """Read one byte."""

        address = validate_address(address)
        return self._data[address]

    def write_u8(self, address: int, value: int) -> None:
        """Write the low 8 bits of ``value`` to one byte."""

        address = validate_address(address)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"memory value must be an int, got {value!r}")
        self._data[address] = value & 0xFF

    def read_u32(self, address: int) -> int:
        """Read a 32-bit little-endian word.

        The address must be 4-byte aligned and the whole word must lie inside
        the 64 KiB address space.
        """

        address = validate_address(address)
        if address % WORD_BYTES != 0:
            raise UnalignedAccessError(f"unaligned 32-bit read at address 0x{address:X}")
        if address + WORD_BYTES > MEMORY_SIZE:
            raise AddressOutOfRangeError(f"32-bit read at 0x{address:X} crosses end of memory")
        return int.from_bytes(self._data[address : address + WORD_BYTES], "little")

    def write_u32(self, address: int, value: int) -> None:
        """Write the low 32 bits of ``value`` as a little-endian word."""

        address = validate_address(address)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"memory value must be an int, got {value!r}")
        if address % WORD_BYTES != 0:
            raise UnalignedAccessError(f"unaligned 32-bit write at address 0x{address:X}")
        if address + WORD_BYTES > MEMORY_SIZE:
            raise AddressOutOfRangeError(f"32-bit write at 0x{address:X} crosses end of memory")
        self._data[address : address + WORD_BYTES] = (value & WORD_MASK).to_bytes(
            WORD_BYTES, "little"
        )

    def read_u32x4(self, address: int) -> tuple[int, int, int, int]:
        """Read one aligned 128-bit vector (four little-endian words)."""

        address = self._check_vector_access(address)
        return (
            self.read_u32(address),
            self.read_u32(address + WORD_BYTES),
            self.read_u32(address + 2 * WORD_BYTES),
            self.read_u32(address + 3 * WORD_BYTES),
        )

    def write_u32x4(self, address: int, values: Sequence[int]) -> None:
        """Write one aligned 128-bit vector (four little-endian words)."""

        address = self._check_vector_access(address)
        lanes = list(values)
        if len(lanes) != 4:
            raise ValueError(f"expected 4 lane values, got {len(lanes)}")
        for index, value in enumerate(lanes):
            self.write_u32(address + index * WORD_BYTES, value)

    def _check_vector_access(self, address: int) -> int:
        address = validate_address(address)
        if address % VECTOR_BYTES != 0:
            raise UnalignedAccessError(f"unaligned 128-bit access at address 0x{address:X}")
        if address + VECTOR_BYTES > MEMORY_SIZE:
            raise AddressOutOfRangeError(f"128-bit access at 0x{address:X} crosses end of memory")
        return address

    def read_bytes(self, address: int, length: int) -> bytes:
        """Read ``length`` bytes starting at ``address``."""

        address = validate_address(address)
        if length < 0:
            raise ValueError("length must not be negative")
        end = address + length
        if end > MEMORY_SIZE:
            raise AddressOutOfRangeError(
                f"read of {length} bytes at 0x{address:X} crosses end of memory"
            )
        return bytes(self._data[address:end])

    def write_bytes(self, address: int, data: bytes | bytearray | list[int]) -> None:
        """Write a sequence of bytes starting at ``address``."""

        address = validate_address(address)
        payload = bytes(data)
        end = address + len(payload)
        if end > MEMORY_SIZE:
            raise AddressOutOfRangeError(
                f"write of {len(payload)} bytes at 0x{address:X} crosses end of memory"
            )
        self._data[address:end] = payload

    def snapshot(self) -> bytes:
        """Export a copy of the full memory contents."""

        return bytes(self._data)

    def reset(self) -> None:
        """Clear all memory to zero."""

        self._data = bytearray(MEMORY_SIZE)

    def __len__(self) -> int:
        return MEMORY_SIZE
