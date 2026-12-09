"""SIMD vector register file for TinyGPU v0.2.

The vector unit has 16 architectural vector registers.  Each register is
128 bits wide and is viewed as four independent 32-bit lanes.  Lane operations
use the same 32-bit two's-complement rules as the scalar ALU.
"""

from __future__ import annotations

from collections.abc import Sequence

from .exceptions import LaneIndexError, VectorIndexError

VECTOR_COUNT = 16
LANE_COUNT = 4
LANE_MASK = 0xFFFF_FFFF

VectorValue = tuple[int, int, int, int]


def validate_vector_index(index: int) -> int:
    """Validate a vector register index and return it as an ``int``."""

    if isinstance(index, bool) or not isinstance(index, int):
        raise VectorIndexError(f"vector index must be an int, got {index!r}")
    if not 0 <= index < VECTOR_COUNT:
        raise VectorIndexError(
            f"vector index {index} out of range (expected 0..{VECTOR_COUNT - 1})"
        )
    return index


def validate_lane(lane: int) -> int:
    """Validate a lane index and return it as an ``int``."""

    if isinstance(lane, bool) or not isinstance(lane, int):
        raise LaneIndexError(f"lane index must be an int, got {lane!r}")
    if not 0 <= lane < LANE_COUNT:
        raise LaneIndexError(f"lane index {lane} out of range (expected 0..{LANE_COUNT - 1})")
    return lane


def _check_value(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"vector lane value must be an int, got {value!r}")
    return value & LANE_MASK


class VectorRegisterFile:
    """16 x 4-lane 32-bit vector register file.

    Unlike the scalar ``R0``, ``V0`` is a normal vector register.  The scalar
    zero-register convention is not duplicated in the vector file, so all 16
    vector registers are usable.
    """

    def __init__(self) -> None:
        self._registers: list[list[int]] = [[0] * LANE_COUNT for _ in range(VECTOR_COUNT)]

    def read(self, index: int) -> VectorValue:
        """Return all four lanes of a vector register."""

        index = validate_vector_index(index)
        lanes = self._registers[index]
        return (lanes[0], lanes[1], lanes[2], lanes[3])

    def read_lane(self, index: int, lane: int) -> int:
        """Return one 32-bit lane."""

        index = validate_vector_index(index)
        lane = validate_lane(lane)
        return self._registers[index][lane]

    def write(self, index: int, values: Sequence[int]) -> None:
        """Write four 32-bit lane values, truncating each to 32 bits."""

        index = validate_vector_index(index)
        lanes = list(values)
        if len(lanes) != LANE_COUNT:
            raise ValueError(f"expected {LANE_COUNT} lane values, got {len(lanes)}")
        self._registers[index] = [_check_value(value) for value in lanes]

    def write_lane(self, index: int, lane: int, value: int) -> None:
        """Write one lane and preserve the others."""

        index = validate_vector_index(index)
        lane = validate_lane(lane)
        self._registers[index][lane] = _check_value(value)

    def broadcast(self, index: int, value: int) -> None:
        """Write the same scalar value to every lane."""

        index = validate_vector_index(index)
        lane_value = _check_value(value)
        self._registers[index] = [lane_value] * LANE_COUNT

    def snapshot(self, nonzero_only: bool = False) -> dict[int, VectorValue]:
        """Export vector state as a dictionary of lane tuples."""

        result: dict[int, VectorValue] = {}
        for index in range(VECTOR_COUNT):
            value = self.read(index)
            if nonzero_only and not any(value):
                continue
            result[index] = value
        return result

    def reset(self) -> None:
        """Clear every vector register to zero."""

        self._registers = [[0] * LANE_COUNT for _ in range(VECTOR_COUNT)]

    def __len__(self) -> int:
        return VECTOR_COUNT
