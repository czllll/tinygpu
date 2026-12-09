"""Unit tests for the v0.3 multi-core machine and scheduler."""

from __future__ import annotations

import pytest
from tinygpu.assembler import assemble
from tinygpu.exceptions import (
    CoreIndexError,
    EmptyProgramError,
    ExecutionHaltedError,
    MaxStepsExceededError,
)
from tinygpu.instruction import Instruction, Opcode
from tinygpu.machine import Machine, MachineMemoryAccess, MachineTraceEntry
from tinygpu.memory import Memory


def test_default_machine_has_four_cores_and_shared_memory() -> None:
    machine = Machine()
    assert machine.core_count == 4
    assert len(machine.cores) == 4
    assert [core.core_id for core in machine.cores] == [0, 1, 2, 3]
    assert all(core.core_count == 4 for core in machine.cores)
    assert all(core.memory is machine.memory for core in machine.cores)
    assert machine.halted is False
    assert machine.cycles == 0


def test_cores_have_private_register_files() -> None:
    machine = Machine(core_count=2)
    machine.write_register(0, "R1", 11)
    machine.write_register(1, "R1", 22)
    machine.write_vector(0, "V1", [1, 2, 3, 4])
    machine.write_vector(1, "V1", [5, 6, 7, 8])
    assert machine.read_register(0, "R1") == 11
    assert machine.read_register(1, "R1") == 22
    assert machine.read_vector(0, "V1") == (1, 2, 3, 4)
    assert machine.read_vector(1, "V1") == (5, 6, 7, 8)


def test_machine_accepts_external_shared_memory() -> None:
    memory = Memory()
    memory.write_u32(0, 99)
    machine = Machine(core_count=2, memory=memory)
    assert machine.memory is memory
    assert machine.read_memory(0) == 99
    machine.write_memory(4, 123)
    assert memory.read_u32(4) == 123


@pytest.mark.parametrize("core_count", [0, -1])
def test_invalid_core_count(core_count: int) -> None:
    with pytest.raises(ValueError):
        Machine(core_count=core_count)


@pytest.mark.parametrize("core_count", [True, "4", 4.0, None])
def test_non_integer_core_count(core_count: object) -> None:
    with pytest.raises(TypeError):
        Machine(core_count=core_count)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_cycles", [0, -1])
def test_invalid_max_cycles(max_cycles: int) -> None:
    with pytest.raises(ValueError):
        Machine(max_cycles=max_cycles)


def test_invalid_core_index() -> None:
    machine = Machine(core_count=2)
    for core_id in (-1, 2, 10):
        with pytest.raises(CoreIndexError):
            machine.read_register(core_id, "R1")
    with pytest.raises(CoreIndexError):
        machine.core(True)  # type: ignore[arg-type]


def test_load_program_and_encoded_words_go_to_all_cores() -> None:
    program = assemble("LI R1, 5\nHALT")
    machine = Machine(core_count=3)
    machine.load_program(program)
    assert all(core.program == tuple(program) for core in machine.cores)

    words = [Instruction(Opcode.LI, rd=2, imm=7).encode(), Instruction(Opcode.HALT).encode()]
    machine.load_program(words)
    assert all(core.program[0] == Instruction(Opcode.LI, rd=2, imm=7) for core in machine.cores)


def test_empty_program_rejected() -> None:
    machine = Machine()
    with pytest.raises(EmptyProgramError):
        machine.load_program([])
    with pytest.raises(EmptyProgramError):
        machine.step()


def test_load_assembly_file(tmp_path) -> None:
    path = tmp_path / "program.asm"
    path.write_text("LI R1, 42\nHALT\n", encoding="utf-8")
    machine = Machine(core_count=2)
    machine.load_assembly_file(path)
    machine.run()
    assert machine.read_register(0, "R1") == 42
    assert machine.read_register(1, "R1") == 42


def test_step_executes_one_instruction_per_runnable_core() -> None:
    machine = Machine(core_count=3)
    machine.load_assembly("LI R1, 1\nLI R2, 2\nHALT")
    assert machine.step() == 3
    assert machine.cycles == 1
    assert all(core.pc == 1 for core in machine.cores)
    assert machine.step() == 3
    assert machine.step() == 3
    assert machine.halted is True
    assert machine.cycles == 3
    assert [entry.core_id for entry in machine.trace[:3]] == [0, 1, 2]
    assert [entry.cycle for entry in machine.trace[:3]] == [0, 0, 0]
    assert [entry.cycle for entry in machine.trace[3:6]] == [1, 1, 1]


def test_run_returns_cycles_and_reports_halt() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly("LI R1, 1\nHALT")
    assert machine.run() == 2
    assert machine.halted is True
    assert machine.cycles == 2
    with pytest.raises(ExecutionHaltedError):
        machine.step()


def test_run_budget_exceeded() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly("loop:\nJMP loop")
    with pytest.raises(MaxStepsExceededError):
        machine.run(max_cycles=5)
    assert machine.cycles == 5


def test_run_after_halt_returns_zero() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly("HALT")
    assert machine.run() == 1
    assert machine.run() == 0


def test_scheduler_skips_halted_cores() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly(
        """
        CSRR R1, CORE_ID
        BEQ R1, R0, done
        LI R2, 7
        done:
        HALT
        """
    )
    machine.run()
    assert machine.read_register(0, "R1") == 0
    assert machine.read_register(0, "R2") == 0
    assert machine.read_register(1, "R2") == 7
    # Core 0 halts on the third issue cycle while core 1 continues one more.
    assert machine.cycles == 4
    assert machine.trace[-1].core_id == 1
    assert machine.trace[-1].instruction.opcode is Opcode.HALT


def test_barrier_releases_when_other_core_has_halted() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly(
        """
        CSRR R1, CORE_ID
        BEQ R1, R0, done
        BAR
        LI R2, 7
        done:
        HALT
        """
    )
    machine.run()
    assert machine.read_register(1, "R2") == 7
    assert machine.halted is True


def test_memory_log_carries_cycle_and_core() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly(
        """
        CSRR R1, CORE_ID
        LI R2, 16
        MUL R3, R1, R2
        LI R4, 7
        STORE R4, [R3]
        HALT
        """
    )
    machine.run()
    assert all(isinstance(entry, MachineMemoryAccess) for entry in machine.memory_log)
    assert len(machine.memory_log) == 2
    first, second = machine.memory_log
    assert first.core_id == 0 and first.address == 0
    assert second.core_id == 1 and second.address == 16
    assert first.cycle == second.cycle == 4
    assert machine.read_memory(0) == 7
    assert machine.read_memory(16) == 7


def test_trace_entries_are_typed_and_ordered() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly("LI R1, 1\nHALT")
    machine.run()
    assert all(isinstance(entry, MachineTraceEntry) for entry in machine.trace)
    assert [(entry.cycle, entry.core_id, entry.pc) for entry in machine.trace] == [
        (0, 0, 0),
        (0, 1, 0),
        (1, 0, 1),
        (1, 1, 1),
    ]


def test_register_and_vector_accessors() -> None:
    machine = Machine(core_count=2)
    machine.write_register(1, "R2", 123)
    machine.write_vector(1, "V3", 5)
    machine.write_vector_lane(1, "V3", 2, 9)
    assert machine.read_register(1, 2) == 123
    assert machine.read_register(1, "r2") == 123
    assert machine.read_vector(1, "v3") == (5, 5, 9, 5)
    assert machine.read_vector_lane(1, "V3", 2) == 9


def test_memory_accessors() -> None:
    machine = Machine()
    machine.write_memory(0, 0x1122_3344)
    machine.write_memory(4, 0xAB, size=1)
    machine.write_memory_bytes(8, b"\x01\x02")
    assert machine.read_memory(0) == 0x1122_3344
    assert machine.read_memory(4, size=1) == 0xAB
    assert machine.read_memory_bytes(8, 2) == b"\x01\x02"
    with pytest.raises(ValueError):
        machine.read_memory(0, size=2)
    with pytest.raises(ValueError):
        machine.write_memory(0, 1, size=8)


def test_restart_preserves_memory_and_registers_reset_clears_them() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly("LI R1, 3\nHALT")
    machine.run()
    machine.write_memory(0, 77)
    machine.restart()
    assert machine.cycles == 0
    assert machine.trace == []
    assert machine.read_register(0, "R1") == 3
    assert machine.read_memory(0) == 77
    assert machine.halted is False

    machine.run()
    machine.reset()
    assert machine.read_register(0, "R1") == 0
    assert machine.read_memory(0) == 0
    assert machine.read_vector(0, "V1") == (0, 0, 0, 0)
    assert machine.halted is False


def test_reset_can_clear_program() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly("HALT")
    machine.reset(clear_program=True)
    assert all(core.program == () for core in machine.cores)


def test_dump_helpers() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly("LI R1, 5\nVLI V1, 2\nHALT")
    machine.run()
    registers = machine.dump_registers(0, nonzero_only=True)
    vectors = machine.dump_vectors(0, nonzero_only=True)
    assert "R1 = 5" in registers
    assert "V1 = [2, 2, 2, 2]" in vectors
    trace = machine.dump_trace()
    assert "[0000] C0 [0000] LI R1, 5" in trace
    state = machine.dump_state()
    assert "Cores = 2" in state
    assert "Cycles = 3" in state
    assert "Core 1:" in state


def test_debug_output(capsys: pytest.CaptureFixture[str]) -> None:
    machine = Machine(core_count=2)
    machine.load_assembly("LI R1, 5\nHALT")
    machine.run(debug=True)
    out = capsys.readouterr().out
    assert "[0000] C0 [0000] LI R1, 5" in out
    assert "[0000] C1 [0000] LI R1, 5" in out
    assert "Execution completed." in out
    assert "Cycles: 2" in out
    assert "Instructions: 4" in out
    assert "Core 0:" in out
    assert "R1 = 5" in out
