"""End-to-end integration tests for the TinyGPU facade."""

from __future__ import annotations

import pytest
from tinygpu import Machine, TinyGPU
from tinygpu.exceptions import ExecutionHaltedError
from tinygpu.instruction import Opcode


def test_readme_example() -> None:
    gpu = TinyGPU()
    program = """
    LI R1, 10
    LI R2, 20
    ADD R3, R1, R2
    HALT
    """
    gpu.load_assembly(program)
    assert gpu.run() == 4
    assert gpu.read_register("R3") == 30
    assert gpu.read_register(3) == 30
    assert gpu.halted is True
    assert gpu.step_count == 4


def test_example_one_integer_arithmetic() -> None:
    gpu = TinyGPU()
    gpu.load_assembly(
        """
        LI R1, 10
        LI R2, 20
        ADD R3, R1, R2
        MUL R4, R3, R2
        HALT
        """
    )
    gpu.run()
    assert gpu.read_register("R3") == 30
    assert gpu.read_register("R4") == 600


def test_example_two_loop_sum_1_to_100() -> None:
    gpu = TinyGPU()
    gpu.load_assembly(
        """
        # R1 = accumulator, R2 = counter, R3 = limit
        LI R1, 0
        LI R2, 0
        LI R3, 100
    loop:
        ADDI R2, R2, 1
        ADD R1, R1, R2
        BNE R2, R3, loop
        HALT
        """
    )
    steps = gpu.run()
    assert gpu.read_register("R1") == 5050
    assert steps == 3 + 100 * 3 + 1


def test_example_three_memory_read_write() -> None:
    gpu = TinyGPU()
    gpu.load_assembly(
        """
        LI R1, 0            # base address
        LI R2, 11
        STORE R2, [R1]
        LI R2, 22
        STORE R2, [R1 + 4]
        LI R2, 33
        STORE R2, [R1 + 8]

        LOAD R3, [R1]
        LOAD R4, [R1 + 4]
        LOAD R5, [R1 + 8]
        ADD R6, R3, R4
        ADD R6, R6, R5
        HALT
        """
    )
    gpu.run()
    assert gpu.read_register("R3") == 11
    assert gpu.read_register("R4") == 22
    assert gpu.read_register("R5") == 33
    assert gpu.read_register("R6") == 66
    assert gpu.read_memory(0) == 11
    assert gpu.read_memory(4) == 22
    assert gpu.read_memory(8) == 33
    assert len(gpu.memory_log) == 6


def test_manual_step_execution() -> None:
    gpu = TinyGPU()
    gpu.load_assembly("LI R1, 1\nADDI R1, R1, 1\nHALT")
    assert gpu.step().opcode is Opcode.LI
    assert gpu.pc == 1
    assert gpu.read_register("R1") == 1
    gpu.step()
    assert gpu.read_register("R1") == 2
    gpu.step()
    assert gpu.halted
    with pytest.raises(ExecutionHaltedError):
        gpu.step()


def test_register_and_memory_api() -> None:
    gpu = TinyGPU()
    gpu.write_register("R1", 0x1_0000_0001)
    assert gpu.read_register("R1") == 1
    gpu.write_register("R0", 99)
    assert gpu.read_register("R0") == 0
    gpu.write_memory(0x20, 0xDEAD_BEEF)
    assert gpu.read_memory(0x20) == 0xDEAD_BEEF
    assert gpu.read_memory(0x20, size=1) == 0xEF
    gpu.write_memory(0x24, 0xAB, size=1)
    assert gpu.read_memory(0x24, size=1) == 0xAB
    gpu.write_memory_bytes(0x30, b"GPU!")
    assert gpu.read_memory_bytes(0x30, 4) == b"GPU!"
    with pytest.raises(ValueError):
        gpu.read_memory(0, size=2)
    with pytest.raises(ValueError):
        gpu.write_memory(0, 0, size=8)


def test_debug_output(capsys: pytest.CaptureFixture[str]) -> None:
    gpu = TinyGPU()
    gpu.load_assembly("LI R1, 10\nLI R2, 20\nADD R3, R1, R2\nHALT")
    gpu.run(debug=True)
    out = capsys.readouterr().out
    assert "[0000] LI R1, 10" in out
    assert "[0001] LI R2, 20" in out
    assert "[0002] ADD R3, R1, R2" in out
    assert "[0003] HALT" in out
    assert "Execution completed." in out
    assert "Steps: 4" in out
    assert "R3 = 30" in out
    assert "R0" not in out


def test_debug_is_off_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    gpu = TinyGPU()
    gpu.load_assembly("LI R1, 1\nHALT")
    gpu.run()
    assert capsys.readouterr().out == ""


def test_dump_helpers() -> None:
    gpu = TinyGPU()
    gpu.load_assembly("LI R1, 10\nLI R2, 20\nADD R3, R1, R2\nHALT")
    gpu.run()
    registers = gpu.dump_registers(nonzero_only=True)
    assert "R1 = 10" in registers
    assert "R2 = 20" in registers
    assert "R3 = 30" in registers
    assert "R0" not in registers

    gpu.write_memory(0, 0x41424344)
    dump = gpu.dump_memory(0, 16)
    assert "0x0000:" in dump
    assert "44 43 42 41" in dump

    state = gpu.dump_state()
    assert "PC = 0x0004 (4)" in state
    assert "Halted = True" in state
    assert "Current instruction = HALT" in state

    assert gpu.dump_trace().splitlines()[0] == "[0000] LI R1, 10"
    assert gpu.trace[0].pc == 0
    assert gpu.current_instruction is not None
    assert gpu.current_instruction.opcode is Opcode.HALT
    assert gpu.program[0].opcode is Opcode.LI


def test_reset_and_restart() -> None:
    gpu = TinyGPU()
    gpu.load_assembly("LI R1, 5\nHALT")
    gpu.run()
    gpu.write_memory(0, 123)

    gpu.restart()
    assert gpu.pc == 0
    assert gpu.halted is False
    assert gpu.read_register("R1") == 5
    assert gpu.read_memory(0) == 123

    gpu.reset()
    assert gpu.read_register("R1") == 0
    assert gpu.read_memory(0) == 0
    assert gpu.pc == 0
    assert gpu.halted is False
    assert gpu.program  # program survives reset

    gpu.reset(clear_program=True)
    assert gpu.program == ()


def test_execution_through_encoded_words(tmp_path) -> None:
    source = "LI R1, 6\nLI R2, 7\nMUL R3, R1, R2\nHALT"
    gpu = TinyGPU()
    gpu.load_assembly(source)
    words = [instruction.encode() for instruction in gpu.program]

    encoded_gpu = TinyGPU()
    encoded_gpu.load_words(words)
    encoded_gpu.run()
    assert encoded_gpu.read_register("R3") == 42

    path = tmp_path / "program.asm"
    path.write_text(source, encoding="utf-8")
    file_gpu = TinyGPU()
    file_gpu.load_assembly_file(path)
    file_gpu.run()
    assert file_gpu.read_register("R3") == 42


def test_large_32bit_immediates() -> None:
    gpu = TinyGPU()
    gpu.load_assembly(
        """
        LI R1, 0x11223344
        LI R2, 0x80000000
        XOR R3, R1, R2
        HALT
        """
    )
    gpu.run()
    assert gpu.read_register("R1") == 0x1122_3344
    assert gpu.read_register("R2") == 0x8000_0000
    assert gpu.read_register("R3") == 0x9122_3344
    # LI values beyond 18 bits expand to LUI + ADDI.
    assert len(gpu.program) == 6


def test_simd_vector_program() -> None:
    gpu = TinyGPU()
    gpu.load_assembly(
        """
        LI R1, 0
        VLI V1, 10
        VLI V2, 20
        VADD V3, V1, V2
        VMUL V4, V3, V2
        VSTORE V4, [R1]
        VLOAD V5, [R1]
        VEXTRACT R2, V5, 0
        VEXTRACT R3, V5, 1
        VEXTRACT R4, V5, 2
        VEXTRACT R5, V5, 3
        ADD R6, R2, R3
        ADD R6, R6, R4
        ADD R6, R6, R5
        HALT
        """
    )
    gpu.run()
    assert gpu.read_vector("V3") == (30, 30, 30, 30)
    assert gpu.read_vector("V4") == (600, 600, 600, 600)
    assert gpu.read_vector("V5") == (600, 600, 600, 600)
    assert gpu.read_memory(0) == 600
    assert gpu.read_memory(4) == 600
    assert gpu.read_memory(8) == 600
    assert gpu.read_memory(12) == 600
    assert gpu.read_register("R6") == 2400
    assert len(gpu.memory_log) == 8


def test_vector_public_api() -> None:
    gpu = TinyGPU()
    gpu.write_vector("V1", [1, 2, 3, 4])
    assert gpu.read_vector("V1") == (1, 2, 3, 4)
    assert gpu.read_vector(1) == (1, 2, 3, 4)
    assert gpu.read_vector("v1") == (1, 2, 3, 4)
    assert gpu.read_vector_lane("V1", 2) == 3

    gpu.write_vector_lane("V1", 2, 99)
    assert gpu.read_vector("V1") == (1, 2, 99, 4)

    gpu.write_vector("V2", 7)
    assert gpu.read_vector("V2") == (7, 7, 7, 7)

    dump = gpu.dump_vectors(nonzero_only=True)
    assert "V1 = [1, 2, 99, 4]" in dump
    assert "V2 = [7, 7, 7, 7]" in dump
    assert "V0" not in dump

    gpu.reset()
    assert gpu.read_vector("V1") == (0, 0, 0, 0)
    assert gpu.dump_vectors(nonzero_only=True) == ""


def test_vector_debug_output(capsys: pytest.CaptureFixture[str]) -> None:
    gpu = TinyGPU()
    gpu.load_assembly("VLI V1, 3\nHALT")
    gpu.run(debug=True)
    out = capsys.readouterr().out
    assert "[0000] VLI V1, 3" in out
    assert "Vectors:" in out
    assert "V1 = [3, 3, 3, 3]" in out


def test_results_are_produced_by_instruction_execution() -> None:
    # A deliberately indirect computation: 7 * 9 - 3 must come from the ISA,
    # not from Python evaluating the expected value.
    gpu = TinyGPU()
    gpu.load_assembly(
        """
        LI R1, 7
        LI R2, 9
        MUL R3, R1, R2
        ADDI R4, R3, -3
        HALT
        """
    )
    gpu.run()
    assert gpu.read_register("R4") == 60
    assert gpu.step_count == 5


def test_multicore_spmd_program() -> None:
    machine = Machine(core_count=4)
    machine.load_assembly(
        """
        CSRR R1, CORE_ID
        CSRR R2, NCORES
        LI R3, 4
        SHL R4, R1, R3
        VBCAST V1, R1
        VLI V2, 100
        VADD V1, V1, V2
        VSTORE V1, [R4]
        HALT
        """
    )
    assert machine.run() == 9
    assert machine.core_count == 4
    for core_id in range(4):
        value = 100 + core_id
        assert machine.read_register(core_id, "R1") == core_id
        assert machine.read_register(core_id, "R2") == 4
        assert machine.read_vector(core_id, "V1") == (value,) * 4
        assert machine.read_memory(core_id * 16) == value
    assert len(machine.trace) == 36
    assert len(machine.memory_log) == 16
    assert machine.trace[0].core_id == 0
    assert machine.trace[1].core_id == 1
    assert machine.trace[1].cycle == 0


def test_multicore_barrier_orders_shared_memory() -> None:
    machine = Machine(core_count=2)
    machine.load_assembly(
        """
        CSRR R1, CORE_ID
        BEQ R1, R0, slow
        LI R5, 0
        BAR
        LOAD R6, [R5]
        JMP done
        slow:
        LI R5, 0
        LI R7, 0xAA
        STORE R7, [R5]
        BAR
        done:
        HALT
        """
    )
    machine.run()
    assert machine.read_memory(0) == 0xAA
    assert machine.read_register(0, "R6") == 0
    assert machine.read_register(1, "R6") == 0xAA


def test_single_core_facade_control_instructions() -> None:
    gpu = TinyGPU()
    gpu.load_assembly("CSRR R1, CORE_ID\nCSRR R2, NCORES\nBAR\nHALT")
    assert gpu.run() == 4
    assert gpu.read_register("R1") == 0
    assert gpu.read_register("R2") == 1
    assert gpu.halted is True
