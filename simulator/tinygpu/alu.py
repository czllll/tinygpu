"""32-bit arithmetic logic unit for TinyGPU.

All values enter and leave the ALU as unsigned 32-bit integers.  Signed
operations (``DIV`` and ``SAR``) reinterpret the operands as two's-complement
32-bit integers internally and convert the result back to the unsigned
representation.  This mirrors the behaviour of a hardware ALU, where the bit
pattern is unchanged and only the interpretation differs.
"""

from __future__ import annotations

from .exceptions import DivideByZeroError

WORD_BITS = 32
WORD_MASK = 0xFFFF_FFFF
SIGN_BIT = 0x8000_0000
SHIFT_MASK = 0x1F


def to_unsigned(value: int) -> int:
    """Truncate an arbitrary Python integer to an unsigned 32-bit word."""

    return value & WORD_MASK


def to_signed(value: int) -> int:
    """Interpret the low 32 bits of ``value`` as a signed integer."""

    value &= WORD_MASK
    if value & SIGN_BIT:
        return value - (1 << WORD_BITS)
    return value


def add(a: int, b: int) -> int:
    """Return ``(a + b) mod 2**32``."""

    return (a + b) & WORD_MASK


def sub(a: int, b: int) -> int:
    """Return ``(a - b) mod 2**32``."""

    return (a - b) & WORD_MASK


def mul(a: int, b: int) -> int:
    """Return the low 32 bits of the product ``a * b``."""

    return (a * b) & WORD_MASK


def div(a: int, b: int) -> int:
    """Signed 32-bit division truncated toward zero.

    Python's ``//`` rounds toward negative infinity, so the magnitude is
    divided explicitly and the sign is restored afterwards.  The overflow case
    ``INT32_MIN / -1`` wraps to ``INT32_MIN`` as it would in two's complement
    hardware.
    """

    dividend = to_signed(a)
    divisor = to_signed(b)
    if divisor == 0:
        raise DivideByZeroError("DIV: division by zero")

    quotient = abs(dividend) // abs(divisor)
    if (dividend < 0) != (divisor < 0):
        quotient = -quotient
    return quotient & WORD_MASK


def and_(a: int, b: int) -> int:
    """Bitwise AND."""

    return (a & b) & WORD_MASK


def or_(a: int, b: int) -> int:
    """Bitwise OR."""

    return (a | b) & WORD_MASK


def xor(a: int, b: int) -> int:
    """Bitwise XOR."""

    return (a ^ b) & WORD_MASK


def not_(a: int) -> int:
    """Bitwise complement of the low 32 bits."""

    return (~a) & WORD_MASK


def shl(a: int, b: int) -> int:
    """Logical left shift; the shift amount uses the low 5 bits."""

    return (a << (b & SHIFT_MASK)) & WORD_MASK


def shr(a: int, b: int) -> int:
    """Logical right shift; the shift amount uses the low 5 bits."""

    return (a & WORD_MASK) >> (b & SHIFT_MASK)


def sar(a: int, b: int) -> int:
    """Arithmetic right shift of a signed 32-bit value."""

    return (to_signed(a) >> (b & SHIFT_MASK)) & WORD_MASK


class ALU:
    """Stateless ALU facade exposing the operations used by the core.

    The methods are static so both ``ALU.add(a, b)`` and an instance call
    ``ALU().add(a, b)`` behave identically.
    """

    add = staticmethod(add)
    sub = staticmethod(sub)
    mul = staticmethod(mul)
    div = staticmethod(div)
    and_ = staticmethod(and_)
    or_ = staticmethod(or_)
    xor = staticmethod(xor)
    not_ = staticmethod(not_)
    shl = staticmethod(shl)
    shr = staticmethod(shr)
    sar = staticmethod(sar)
