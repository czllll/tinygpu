# TinyGPU v0.3 example: barrier synchronization.
# Core 0 takes the "slow" path and writes 0xAA to address 0.
# All other cores wait at BAR until core 0 arrives, then load the value.
# Without the barrier a fast core could read memory before the write.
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
