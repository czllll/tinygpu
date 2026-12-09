#!/usr/bin/env python3
"""Run a TinyGPU assembly example.

Usage::

    python scripts/run_example.py examples/arithmetic.asm
    python scripts/run_example.py examples/loop.asm --debug
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulator"))

from tinygpu import TinyGPU  # noqa: E402  (path setup must happen first)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a TinyGPU assembly program")
    parser.add_argument(
        "program",
        nargs="?",
        default=str(ROOT / "examples" / "arithmetic.asm"),
        help="path to a .asm file (default: examples/arithmetic.asm)",
    )
    parser.add_argument("--debug", action="store_true", help="print the execution trace")
    parser.add_argument(
        "--max-steps", type=int, default=10_000, help="execution budget (default: 10000)"
    )
    args = parser.parse_args(argv)

    path = Path(args.program)
    if not path.is_file():
        parser.error(f"program file not found: {path}")

    gpu = TinyGPU()
    gpu.load_assembly_file(path)
    if args.debug:
        gpu.run(max_steps=args.max_steps, debug=True)
    else:
        steps = gpu.run(max_steps=args.max_steps)
        print(f"Executed {steps} step(s).")
        print("Registers:")
        print(gpu.dump_registers(nonzero_only=True) or "(all zero)")
        vectors = gpu.dump_vectors(nonzero_only=True)
        if vectors:
            print("Vectors:")
            print(vectors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
