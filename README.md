# NPU Software Stack 学习环境

基于 **PyTorch (privateuse1) + vLLM (platform plugin) + Triton (hardware backend)** 三层框架,
共享一套 NPU Runtime, 为自研 NPU 构建软件栈的完整学习项目。

**架构**: Command Processor 模式 (类似 AMD) — Host 提交命令包到 SoC LPDDR,
SoC 的 RISC-V 取包做前置处理, CP dispatch 到 NPU/DMA/MCU。

## 核心架构: 三层共享一套 Runtime

```
┌─────────────────────────────────────────────────────────────────────┐
│  PyTorch ── privateuse1 ──┐                                        │
│                            ├──→ NPU Runtime (单例)             │
│  vLLM   ── platform plugin┤     ┌──────────────────────────────┐   │
│                            │     │ 1. 构建命令包 (CommandPacket)│   │
│  Triton ── hardware backend┘     │ 2. DMA → SoC LPDDR         │   │
│                                 │ 3. doorbell → 通知 CP       │   │
│                                 │ 4. 轮询 LPDDR → 等完成      │   │
│                                 │                              │   │
│                                 │ sim: Python bytearray        │   │
│                                 │ qemu: ivshmem/shared mem     │   │
│                                 │ hw: PCIe DMA → LPDDR         │   │
│                                 └──────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
                                    │ PCIe DMA
                                    ▼
                    ┌────────────────────────────────┐
                    │  SoC (RISC-V + Command Processor)│
                    │  ┌─────┐    ┌─────┐    ┌─────┐ │
                    │  │ RISC-V│ → │ CP  │ → │NPU  │ │
                    │  │取包   │    │queue│    │DMA  │ │
                    │  │前置   │    │dispatch│MCU │ │
                    │  └─────┘    └─────┘    └─────┘ │
                    │  LPDDR: cmd_queue + data_buf  │
                    └────────────────────────────────┘
```

## 目录结构

```
npu-sw-stack/
├── runtime/
│   └── npu_runtime.py       # 共享 Runtime (唯一实现)
├── docs/
│   ├── 01_architecture.md         # 整体架构
│   ├── 02_development_flow.md     # 开发流程
│   ├── 03_deepseek_integration.md # DeepSeek 集成
│   └── 04_shared_runtime_architecture.md  # ★ 三层共享 Runtime
├── examples/
│   ├── 01_pytorch_custom_op/      # PyTorch 算子基础
│   ├── 02_triton_kernel/          # Triton Kernel 基础
│   ├── 03_pcie_backend/           # PCIe 通信层
│   ├── 04_vllm_integration/       # vLLM Worker 基础
│   ├── 05_deepseek_e2e/           # DeepSeek 端到端
│   └── 06_shared_runtime/         # ★ 三层共享 Runtime
│       ├── pytorch_privateuse1.py # PyTorch privateuse1 适配
│       ├── vllm_platform.py       # vLLM platform plugin 适配
│       └── triton_backend.py      # Triton hardware backend 适配
├── scripts/
│   ├── setup_env.sh
│   └── run_all_tests.sh
└── tests/
    └── test_integration.py
```

## 三层插件机制

| 框架 | 插件机制 | 注册 API | 设备字符串 |
|------|---------|---------|-----------|
| **PyTorch** | privateuse1 | `torch.utils.rename_privateuse1_backend()` | `privateuseone` |
| **vLLM** | platform plugin | `vllm.platforms.current_platform = ...` | `npu` |
| **Triton** | hardware backend | `triton.backends.register()` | `npu` |

## 快速开始

> **环境要求: Python 3.10 / 3.11 / 3.12**
>
> `requirements.txt` 锁定的 `torch==2.4.0` / `triton==3.0.0` / `numpy==1.26.0`
> 没有 cp313+ 轮子。在 3.13 及更新的解释器上用 `--unpinned`
> (装最新轮子, 版本不再锁定), 或换 3.12:
> `PYTHON=python3.12 bash scripts/setup_env.sh`。

```bash
# 1. 安装环境 (检查 Python 版本 → 建 venv ~/npu-env → 按锁定版本安装 → 体检)
bash scripts/setup_env.sh
source ~/npu-env/bin/activate

#    国内网络建议指定镜像:
#    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash scripts/setup_env.sh
#    可选: 需要真正接 vLLM 时再加 --with-vllm (它会覆盖 torch 版本)

# 2. 体检 (版本 / 依赖 / Triton 驱动 / Runtime 冒烟)
bash scripts/doctor.sh

# 3. 一键跑全部测试
bash scripts/run_all_tests.sh

# 4. 逐层学习
cd examples/06_shared_runtime && python triton_backend.py   # 验证三层共享 runtime
cd ../01_pytorch_custom_op    && python custom_add_op.py
cd ../02_triton_kernel        && python matmul_kernel.py    # 无 GPU 时 kernel 用例 SKIP
cd ../03_pcie_backend         && python -c "from pcie_device import PCIeDevice; print('OK')"
cd ../05_deepseek_e2e         && python run_inference.py
```

> 没有 GPU 的机器可以完整跑完所有用例: Triton 的 GEMM/Attention kernel
> 会打印 `SKIP` 并按通过处理 (RISC-V codegen 部分照常验证),
> `scripts/doctor.sh` 会提前告诉你属于哪种情况。

## 关键概念

| 概念 | 说明 |
|------|------|
| **privateuse1** | PyTorch 自定义后端机制, 注册后设备字符串为 `privateuseone` |
| **platform plugin** | vLLM 的平台抽象, 替代 CUDA/CPU |
| **hardware backend** | Triton 的可插拔代码生成器后端 |
| **Shared Runtime** | 三层共用的唯一 Runtime 实现 (单例) |
| **PCIe BAR** | Host 通过 mmap 访问 NPU 寄存器 |
| **DMA Ring** | Host↔NPU 数据搬运描述符环 |
