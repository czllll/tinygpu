# TinyGPU v0.2 example: SIMD vector arithmetic and memory.
# All four lanes compute (10 + 20) * 20 = 600.
# The vector is stored, reloaded, and its lanes are reduced to R6 = 2400.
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
