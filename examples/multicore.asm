# TinyGPU v0.3 example: multi-core SPMD execution.
# Every core runs this same program with its own registers.
# Core i computes 100 + i in all four lanes and writes it to its own
# 16-byte slot: address i * 16.
CSRR R1, CORE_ID
CSRR R2, NCORES
LI R3, 4
SHL R4, R1, R3
VBCAST V1, R1
VLI V2, 100
VADD V1, V1, V2
VSTORE V1, [R4]
HALT
