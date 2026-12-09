# TinyGPU example: integer arithmetic.
# Expected result: R3 = 30, R4 = 600.
LI R1, 10
LI R2, 20
ADD R3, R1, R2
MUL R4, R3, R2
HALT
