"""Unit tests for the SIMD vector register file."""

from __future__ import annotations

import pytest
from tinygpu.exceptions import LaneIndexError, VectorIndexError
from tinygpu.vector import LANE_COUNT, VECTOR_COUNT, VectorRegisterFile


def test_vector_geometry() -> None:
    assert VECTOR_COUNT == 16
    assert LANE_COUNT == 4
    assert len(VectorRegisterFile()) == 16


def test_read_write_roundtrip_and_truncation() -> None:
    vectors = VectorRegisterFile()
    vectors.write(3, [1, 2, 3, 0x1_0000_0004])
    assert vectors.read(3) == (1, 2, 3, 4)
    assert vectors.read_lane(3, 0) == 1
    assert vectors.read_lane(3, 3) == 4

    vectors.write(4, [-1, -2, -3, -4])
    assert vectors.read(4) == (0xFFFF_FFFF, 0xFFFF_FFFE, 0xFFFF_FFFD, 0xFFFF_FFFC)


def test_v0_is_an_ordinary_vector_register() -> None:
    vectors = VectorRegisterFile()
    vectors.write(0, [1, 2, 3, 4])
    assert vectors.read(0) == (1, 2, 3, 4)


def test_lane_write_preserves_other_lanes() -> None:
    vectors = VectorRegisterFile()
    vectors.write(1, [10, 20, 30, 40])
    vectors.write_lane(1, 2, 99)
    assert vectors.read(1) == (10, 20, 99, 40)


def test_broadcast() -> None:
    vectors = VectorRegisterFile()
    vectors.broadcast(5, 7)
    assert vectors.read(5) == (7, 7, 7, 7)


def test_write_requires_four_lanes() -> None:
    vectors = VectorRegisterFile()
    with pytest.raises(ValueError):
        vectors.write(1, [1, 2, 3])
    with pytest.raises(ValueError):
        vectors.write(1, [1, 2, 3, 4, 5])


def test_non_integer_lane_value_raises() -> None:
    vectors = VectorRegisterFile()
    with pytest.raises(TypeError):
        vectors.write(1, [1, True, 3, 4])
    with pytest.raises(TypeError):
        vectors.write_lane(1, 0, "x")  # type: ignore[arg-type]


@pytest.mark.parametrize("index", [-1, 16, 100])
def test_invalid_vector_index(index: int) -> None:
    vectors = VectorRegisterFile()
    with pytest.raises(VectorIndexError):
        vectors.read(index)
    with pytest.raises(VectorIndexError):
        vectors.write(index, [0, 0, 0, 0])


@pytest.mark.parametrize("index", [True, "1", 1.5, None])
def test_non_integer_vector_index(index: object) -> None:
    vectors = VectorRegisterFile()
    with pytest.raises(VectorIndexError):
        vectors.read(index)  # type: ignore[arg-type]


@pytest.mark.parametrize("lane", [-1, 4, 10])
def test_invalid_lane(lane: int) -> None:
    vectors = VectorRegisterFile()
    with pytest.raises(LaneIndexError):
        vectors.read_lane(1, lane)
    with pytest.raises(LaneIndexError):
        vectors.write_lane(1, lane, 0)


@pytest.mark.parametrize("lane", [True, "1", 1.5, None])
def test_non_integer_lane(lane: object) -> None:
    vectors = VectorRegisterFile()
    with pytest.raises(LaneIndexError):
        vectors.read_lane(1, lane)  # type: ignore[arg-type]


def test_snapshot_and_reset() -> None:
    vectors = VectorRegisterFile()
    vectors.write(1, [1, 2, 3, 4])
    vectors.write(2, [0, 0, 0, 0])
    assert vectors.snapshot(nonzero_only=True) == {1: (1, 2, 3, 4)}
    vectors.reset()
    assert vectors.snapshot() == {index: (0, 0, 0, 0) for index in range(16)}
