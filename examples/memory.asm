# TinyGPU example: memory read/write.
# Store 11, 22, and 33 at byte addresses 0, 4, and 8,
# then load them back and sum them into R6.
# Expected result: R6 = 66.
LI R1, 0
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
