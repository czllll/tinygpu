# TinyGPU example: loop sum.
# R1 = accumulator, R2 = counter, R3 = limit.
# Expected result: R1 = 5050 (1 + 2 + ... + 100).
LI R1, 0
LI R2, 0
LI R3, 100
loop:
ADDI R2, R2, 1
ADD R1, R1, R2
BNE R2, R3, loop
HALT
