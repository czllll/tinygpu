#!/usr/bin/env python3
"""Run a TinyGPU v0.3 multi-core assembly program.

Usage::

    python scripts/run_multicore.py
    python scripts/run_multicore.py examples/barrier.asm --cores 2 --debug
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulator"))

from tinygpu import Machine  # noqa: E402  (path setup must happen first)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a multi-core TinyGPU program")
    parser.add_argument(
        "program",
        nargs="?",
        default=str(ROOT / "examples" / "multicore.asm"),
        help="path to a .asm file (default: examples/multicore.asm)",
    )
    parser.add_argument("--cores", type=int, default=4, help="core count (default: 4)")
    parser.add_argument("--debug", action="store_true", help="print the execution trace")
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=10_000,
        help="cycle budget per run (default: 10000)",
    )
    args = parser.parse_args(argv)

    path = Path(args.program)
    if not path.is_file():
        parser.error(f"program file not found: {path}")

    machine = Machine(core_count=args.cores)
    machine.load_assembly_file(path)
    if args.debug:
        machine.run(max_cycles=args.max_cycles, debug=True)
    else:
        cycles = machine.run(max_cycles=args.max_cycles)
        print(f"Executed {cycles} cycle(s) across {machine.core_count} core(s).")
        for core in machine.cores:
            print()
            print(f"Core {core.core_id}:")
            registers = machine.dump_registers(core.core_id, nonzero_only=True)
            print(registers or "(all registers zero)")
            vectors = machine.dump_vectors(core.core_id, nonzero_only=True)
            if vectors:
                print(vectors)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
