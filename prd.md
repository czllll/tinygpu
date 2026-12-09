
# TinyGPU v0.1 — 软件功能模拟器开发需求说明书

**项目名称：** TinyGPU
**版本：** v0.1
**项目阶段：** Software Functional Simulator
**主要语言：** Python 3.12+
**目标平台：** macOS / Apple Silicon
**最终方向：** 自主设计 GPU/GPGPU 架构，并最终通过 FPGA 实现，支持 Transformer 推理。

---

# 一、项目背景与总体目标

## 1.1 项目愿景

TinyGPU 是一个从零开始设计的个人 GPU/GPGPU 项目。

项目不以简单实现矩阵乘法为最终目标，而是希望逐步完成一套相对完整的计算架构，包括：

1. 自主设计指令集（ISA）。
2. 自主设计 GPU 执行模型。
3. 自主设计计算核心（Compute Core）。
4. 自主设计寄存器和存储体系。
5. 自主设计并行计算机制。
6. 自主设计矩阵计算引擎。
7. 实现 Runtime 和 Kernel Library。
8. 最终使用 SystemVerilog 实现硬件，并部署到 FPGA。
9. 长期目标是让 TinyGPU 能够执行 Transformer，并运行小型语言模型。

最终希望形成一个具有自己 ISA、计算核心、内存体系、Runtime 和 Kernel Library 的独立计算平台，而不是只完成一个 FPGA 矩阵乘法 Demo。

## 1.2 当前版本目标

本次仅实现 TinyGPU v0.1。

v0.1 的核心目标：

**使用 Python 构建一个能够完整执行自定义 GPU 指令程序的功能模拟器（Functional Simulator）。**

模拟器需要具备：

- 自定义指令集。
- 指令编码与解码。
- 寄存器文件。
- 模拟 GPU 内存。
- 算术逻辑单元 ALU。
- 指令执行控制器。
- 程序计数器 PC。
- 指令执行循环。
- 基本的程序加载和执行接口。
- 完整的自动化测试。

最终用户应该能够编写一段 TinyGPU 汇编程序，交给模拟器执行，并获得正确结果。

注意：本阶段不要求真正实现 FPGA 硬件，也不要求运行 Transformer。

---

# 二、设计原则

## 2.1 面向未来硬件迁移

这是整个项目最重要的约束。

当前虽然使用 Python，但设计必须考虑未来迁移到 SystemVerilog。

因此：

- 不允许把整个模拟器写成一个大型 Python 函数。
- 不允许依赖 Python 的动态类型特性来掩盖硬件数据宽度。
- 必须明确寄存器位宽。
- 必须明确内存地址宽度。
- 必须明确指令格式。
- 必须明确每条指令的输入、输出和副作用。
- 必须区分组合逻辑与状态更新。
- 必须让模块之间通过明确接口交互。
- 关键行为必须可以通过自动化测试验证。

Python 模拟器的作用是定义未来硬件的行为规范。

## 2.2 功能模拟优先

v0.1 实现 Functional Simulator，而不是 Cycle-Accurate Simulator。

即：

- 必须保证指令执行结果正确。
- 必须模拟寄存器和内存状态。
- 必须按照程序顺序执行指令。
- 不要求精确模拟每个硬件时钟周期。
- 不要求模拟真实 FPGA 的时序和资源占用。

未来再增加 Cycle-Accurate Simulator。

## 2.3 保持架构独立性

不要照搬 NVIDIA CUDA 架构，也不要试图在 v0.1 完整复刻 NVIDIA GPU。

TinyGPU 应当拥有自己的 ISA 和架构设计。

可以参考现有 GPU、RISC-V 和其他开源项目，但需要明确区分参考设计与 TinyGPU 自己的设计。

---

# 三、v0.1 总体架构

模拟器应当采用模块化设计。

逻辑架构如下：

```text
                 TinyGPU Program
                       |
                       v
                Instruction Loader
                       |
                       v
              +-------------------+
              |    TinyGPU Core   |
              |                   |
              |  Program Counter  |
              |  Instruction Reg  |
              |  Control Unit     |
              |                   |
              |  +-------------+  |
              |  | Decode Unit |  |
              |  +-------------+  |
              |         |         |
              |         v         |
              |  +-------------+  |
              |  |     ALU     |  |
              |  +-------------+  |
              |         |         |
              |         v         |
              |  Register File    |
              +-------------------+
                       |
                       v
                Memory Subsystem
                       |
                       v
                 Execution Result
```

v0.1 采用单执行核心设计。

暂时不实现多个 GPU Core、SIMD Lane、Warp Scheduler 和 Matrix Engine 的真实并行执行。

但架构必须允许未来扩展。

---

# 四、基础硬件参数

v0.1 统一采用以下参数。

| 参数             |                  数值 |
| ---------------- | --------------------: |
| 通用寄存器位宽   |                32 bit |
| 通用寄存器数量   |                    16 |
| 数据地址空间     |                 64 KB |
| 内存最小寻址单位 |                1 Byte |
| 地址宽度         |                16 bit |
| 指令宽度         |                32 bit |
| ALU 数据宽度     |                32 bit |
| 整数运算         | 无符号及有符号 32-bit |
| 字节序           |         Little Endian |
| 执行核心数量     |                     1 |
| 指令执行模式     |            Sequential |

寄存器定义：

```text
R0  - R15

R0：硬连线零寄存器，始终为 0
R1 - R15：通用寄存器
```

写入 R0 的操作必须被忽略。

读取 R0 始终返回 0。

所有 32-bit 运算都必须明确处理溢出。

无符号加法：

result = (a + b) & 0xFFFFFFFF

有符号数采用 32-bit 二进制补码表示。

---

# 五、指令集设计（ISA）

v0.1 必须设计自己的指令集。

要求：

1. 每条指令固定为 32 bit。
2. 指令具有明确的 Opcode。
3. 支持指令编码和解码。
4. 支持通过汇编文本编写程序。
5. 支持直接使用结构化 Instruction 对象构造程序。

## 5.1 指令格式

建议采用三种基础格式。

### R-Type

用于寄存器之间的运算。

```text
31       26 25    22 21    18 17    14 13       0
+----------+--------+--------+--------+----------+
|  OPCODE  |   RD   |   RS1  |   RS2  | RESERVED |
+----------+--------+--------+--------+----------+
   6 bit     4 bit    4 bit    4 bit    14 bit
```

### I-Type

用于立即数运算。

```text
31       26 25    22 21    18 17                 0
+----------+--------+--------+-------------------+
|  OPCODE  |   RD   |   RS1  |    IMMEDIATE      |
+----------+--------+--------+-------------------+
   6 bit     4 bit    4 bit        18 bit
```

### M-Type

用于内存访问。

```text
31       26 25    22 21    18 17                 0
+----------+--------+--------+-------------------+
|  OPCODE  |   RD   |   BASE |      OFFSET       |
+----------+--------+--------+-------------------+
   6 bit     4 bit    4 bit        18 bit
```

上述格式为 v0.1 的建议方案。

实现前应当检查字段是否存在冲突，并形成正式的 ISA 规范。

立即数和偏移量采用有符号补码。

## 5.2 必须实现的指令

### 数据移动

| 指令 | 作用       |
| ---- | ---------- |
| MOV  | 寄存器复制 |
| LI   | 加载立即数 |

### 算术运算

| 指令 | 作用           |
| ---- | -------------- |
| ADD  | 加法           |
| SUB  | 减法           |
| MUL  | 乘法低 32 bit  |
| DIV  | 有符号整数除法 |
| ADDI | 加立即数       |

### 逻辑运算

| 指令 | 作用     |
| ---- | -------- |
| AND  | 按位与   |
| OR   | 按位或   |
| XOR  | 按位异或 |
| NOT  | 按位取反 |
| SHL  | 左移     |
| SHR  | 逻辑右移 |
| SAR  | 算术右移 |

### 内存操作

| 指令  | 作用                   |
| ----- | ---------------------- |
| LOAD  | 从内存读取 32-bit 数据 |
| STORE | 向内存写入 32-bit 数据 |

LOAD 和 STORE 必须检查地址合法性及对齐。

v0.1 仅支持 4 Byte 对齐的 32-bit 访问。

### 控制流

| 指令 | 作用         |
| ---- | ------------ |
| JMP  | 无条件跳转   |
| BEQ  | 相等时跳转   |
| BNE  | 不相等时跳转 |
| HALT | 停止执行     |

## 5.3 指令执行规则

每条指令必须定义：

- Opcode。
- 输入寄存器。
- 输出寄存器。
- 立即数。
- 内存访问行为。
- PC 更新行为。
- 异常情况。

例如：

```text
ADD R3, R1, R2
```

语义：

```python
R3 = (R1 + R2) & 0xFFFFFFFF
PC = PC + 1
```

```text
LOAD R3, [R1 + 4]
```

语义：

```python
address = R1 + 4
R3 = memory.read_u32(address)
PC = PC + 1
```

```text
BEQ R1, R2, offset
```

语义：

```python
if R1 == R2:
    PC = PC + 1 + offset
else:
    PC = PC + 1
```

PC 以指令索引为单位，不以字节为单位。

跳转偏移以当前指令的下一条指令为基准。

具体行为必须写入 docs/isa.md。

---

# 六、核心模块开发要求

## 6.1 ALU

文件：

```text
simulator/alu.py
```

实现：

- ADD
- SUB
- MUL
- DIV
- AND
- OR
- XOR
- NOT
- SHL
- SHR
- SAR

要求：

- 支持 32-bit 运算。
- 明确有符号和无符号转换规则。
- 正确处理溢出。
- 除零时抛出明确异常。
- 移位量按照 0–31 处理。
- 所有操作必须有单元测试。

## 6.2 Register File

文件：

```text
simulator/registers.py
```

实现：

- 16 个 32-bit 寄存器。
- R0 固定为 0。
- 支持读写。
- 支持状态导出。
- 支持初始化。
- 检查寄存器索引合法性。

## 6.3 Memory

文件：

```text
simulator/memory.py
```

实现：

- 64 KB 模拟内存。
- Byte Addressable。
- Little Endian。
- read_u8 / write_u8。
- read_u32 / write_u32。
- 地址越界检查。
- 对齐检查。
- 可选支持内存初始化数据。

## 6.4 Instruction

文件：

```text
simulator/instruction.py
```

实现：

- Opcode 枚举。
- Instruction 数据结构。
- R-Type 编码与解码。
- I-Type 编码与解码。
- M-Type 编码与解码。
- 32-bit 指令序列化。
- 非法指令检查。

编码和解码必须满足：

```python
decode(encode(instruction)) == instruction
```

## 6.5 Control Unit / Core

文件：

```text
simulator/core.py
```

实现：

- Program Counter。
- Instruction Fetch。
- Instruction Decode。
- Instruction Execute。
- Register Read / Write。
- Memory Read / Write。
- Branch Handling。
- HALT Handling。

核心执行接口：

```python
core.load_program(program)
core.step()
core.run(max_steps=10000)
```

其中：

- step() 执行一条指令。
- run() 连续执行直到 HALT。
- max_steps 用于防止死循环。
- 程序结束状态需要明确。
- 非法指令必须产生明确异常。

## 6.6 Assembler

文件：

```text
simulator/assembler.py
```

支持简单汇编文本。

示例：

```asm
LI R1, 10
LI R2, 20
ADD R3, R1, R2
HALT
```

要求：

- 解析汇编指令。
- 解析寄存器。
- 解析立即数。
- 支持十进制、十六进制。
- 支持 Label。
- 支持注释。
- 支持跳转标签解析。
- 输出 Instruction 列表。

不要求实现完整编译器。

---

# 七、对外 API

模拟器必须提供简单易用的 Python API。

预期使用方式：

```python
from tinygpu import TinyGPU

gpu = TinyGPU()

program = """
LI R1, 10
LI R2, 20
ADD R3, R1, R2
HALT
"""

gpu.load_assembly(program)
gpu.run()

print(gpu.read_register("R3"))
```

预期输出：

```text
30
```

另外提供：

```python
gpu.step()
gpu.run()
gpu.read_register("R1")
gpu.write_register("R1", 100)
gpu.read_memory(address)
gpu.write_memory(address, value)
gpu.dump_registers()
gpu.dump_memory(start, length)
gpu.reset()
```

需要注意：对外 API 应由 TinyGPU Facade 统一封装，不要让用户直接操作底层内部对象。

---

# 八、调试与可观测性

模拟器必须支持调试。

至少提供：

1. 当前 PC。
2. 当前指令。
3. 执行次数。
4. 寄存器状态。
5. 内存读写记录。
6. 执行轨迹。
7. 异常信息。

建议支持：

```python
gpu.run(debug=True)
```

输出示例：

```text
[0000] LI   R1, 10
[0001] LI   R2, 20
[0002] ADD  R3, R1, R2
[0003] HALT

Execution completed.
Steps: 4

Registers:
R1 = 10
R2 = 20
R3 = 30
```

默认不输出大量日志。

---

# 九、测试要求

使用 pytest。

测试目录：

```text
tests/
├── test_alu.py
├── test_registers.py
├── test_memory.py
├── test_instruction.py
├── test_assembler.py
├── test_core.py
└── test_integration.py
```

必须覆盖以下场景。

## 9.1 ALU

- 正常加减乘除。
- 32-bit 溢出。
- 负数运算。
- AND / OR / XOR。
- 移位。
- 除零异常。

## 9.2 Registers

- 正常读写。
- R0 恒为 0。
- 非法索引。
- 32-bit 数据截断。

## 9.3 Memory

- 正常读写。
- Little Endian。
- 地址越界。
- 非对齐访问。
- 数据宽度限制。

## 9.4 Instruction

- 编码与解码一致性。
- 不同指令格式。
- 非法 Opcode。
- 非法字段。

## 9.5 Core

- 正常指令执行。
- PC 更新。
- 条件跳转。
- 内存读写。
- HALT。
- 最大执行步数。
- 非法指令处理。

## 9.6 集成测试

必须至少完成三个完整程序。

### 示例一：整数计算

```asm
LI R1, 10
LI R2, 20
ADD R3, R1, R2
MUL R4, R3, R2
HALT
```

预期：

```text
R3 = 30
R4 = 600
```

### 示例二：循环累加

使用 ADD、ADDI、BEQ 或 BNE 实现循环。

计算：

```text
1 + 2 + 3 + ... + 100
```

预期：

```text
5050
```

### 示例三：内存读写

将若干整数写入内存，读取后进行加法计算。

验证：

- STORE 正确。
- LOAD 正确。
- 地址计算正确。
- 最终结果正确。

所有测试必须通过。

---

# 十、项目目录结构

建议采用：

```text
tinygpu/
│
├── README.md
├── pyproject.toml
├── .gitignore
│
├── docs/
│   ├── architecture.md
│   ├── isa.md
│   ├── instruction_reference.md
│   └── design_decisions.md
│
├── simulator/
│   └── tinygpu/
│       ├── __init__.py
│       ├── gpu.py
│       ├── alu.py
│       ├── registers.py
│       ├── memory.py
│       ├── instruction.py
│       ├── assembler.py
│       ├── core.py
│       └── exceptions.py
│
├── tests/
│   ├── test_alu.py
│   ├── test_registers.py
│   ├── test_memory.py
│   ├── test_instruction.py
│   ├── test_assembler.py
│   ├── test_core.py
│   └── test_integration.py
│
├── examples/
│   ├── hello_gpu.asm
│   ├── arithmetic.asm
│   ├── loop.asm
│   └── memory.asm
│
└── scripts/
    └── run_example.py
```

允许 Agent 根据实际设计微调目录，但必须保持模块职责清晰。

---

# 十一、技术要求

- Python 3.12+。
- pytest。
- 使用类型注解。
- 使用 dataclass 或其他清晰的数据结构。
- 使用 Enum 管理 Opcode。
- 使用 Ruff 进行代码检查。
- 不引入不必要的第三方依赖。
- 必须支持 macOS Apple Silicon。
- 提供可直接运行的安装说明。
- 所有核心代码必须有适当注释。
- 不允许只写伪代码或 TODO。
- 不允许通过直接计算最终答案绕过指令执行过程。

---

# 十二、明确不在 v0.1 范围内的功能

以下内容暂时不实现：

1. 多 GPU Core。
2. SIMD / SIMT。
3. Warp / Thread Scheduler。
4. Matrix Engine。
5. FP16 / BF16 / FP8。
6. CUDA 兼容。
7. PyTorch Backend。
8. SGLang 接入。
9. Transformer 推理。
10. Cycle-Accurate Simulator。
11. SystemVerilog RTL。
12. FPGA Bitstream。
13. DDR3 / DDR4 控制器。
14. PCIe 驱动。

但当前架构必须考虑这些模块未来的扩展可能。

不要为了未来功能过度设计 v0.1。

---

# 十三、交付物

Agent 必须提交以下成果：

1. 完整 Python 源代码。
2. 完整 pytest 测试代码。
3. README.md。
4. TinyGPU 架构设计文档。
5. ISA 指令规范。
6. 指令编码与解码说明。
7. 示例汇编程序。
8. 安装和运行指南。
9. 测试执行结果。
10. 设计决策记录。

README 必须包含：

- 项目介绍。
- 架构图。
- 环境安装。
- 快速开始。
- 指令集列表。
- 示例程序。
- 测试方法。
- 当前版本限制。
- 下一阶段路线图。

---

# 十四、验收标准

项目必须满足以下全部条件，才能认为 v0.1 完成。

| 验收项目      | 标准                       |
| ------------- | -------------------------- |
| ALU           | 所有规定运算正确           |
| Register File | 16 个寄存器行为正确        |
| Memory        | 64 KB 内存读写正确         |
| ISA           | 指令可以编码和解码         |
| Assembler     | 可以解析示例汇编程序       |
| Core          | 可以逐条执行指令           |
| Branch        | 条件跳转正确               |
| HALT          | 可以正常终止               |
| Debug         | 可以查看执行轨迹           |
| Integration   | 三个示例程序全部正确       |
| Tests         | pytest 全部通过            |
| Documentation | 文档完整                   |
| Environment   | Apple Silicon Mac 可以运行 |

最重要的验收标准：

**必须能够通过 TinyGPU 自己的指令集，执行一段汇编程序，并通过寄存器和内存读取正确结果。不能直接使用 Python 计算程序最终答案。**

---

# 十五、下一阶段路线图

v0.1 完成后，不立即开发 Transformer，而是按照以下方向演进。

| 版本 | 目标                            |
| ---- | ------------------------------- |
| v0.1 | 单核心功能模拟器                |
| v0.2 | 增加 SIMD / Vector Execution    |
| v0.3 | 增加多执行单元和并行调度模型    |
| v0.4 | 增加矩阵计算引擎                |
| v0.5 | 增加 Cycle-Accurate Simulator   |
| v0.6 | 使用 SystemVerilog 实现基础硬件 |
| v0.7 | Verilator 验证 RTL              |
| v0.8 | FPGA 综合和部署                 |
| v0.9 | Runtime / Kernel Library        |
| v1.0 | 执行小型 Transformer 模型       |

具体版本可以根据开发情况调整。

---

# 十六、给 Coding Agent 的最终执行指令

请根据以上需求直接开始实现 TinyGPU v0.1。

执行要求：

1. 先阅读全部需求，形成简短的架构设计和技术决策。
2. 检查指令格式是否存在冲突，必要时先修正并记录理由。
3. 先实现核心模块，再实现 Assembler 和统一 API。
4. 每完成一个模块就编写并运行测试。
5. 不允许跳过测试直接提交完整代码。
6. 不允许擅自增加 CUDA、PyTorch、SGLang 等当前阶段不需要的依赖。
7. 不允许把 Python Simulator 简化成直接调用 NumPy 完成最终计算。
8. 所有指令必须真正经过 Fetch → Decode → Execute 流程。
9. 最后运行全部测试，修复所有错误。
10. 最终提供完整代码、目录结构、测试结果和运行示例。

**请优先保证架构正确、模块边界清晰、未来可迁移到 SystemVerilog，而不是追求代码数量和开发速度。**

如果遇到架构设计上的重要分歧，请记录备选方案、优缺点和最终选择，不要静默改变项目设计。
