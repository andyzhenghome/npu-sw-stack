# NPU Software Stack — 团队协作环境

本文档描述团队协作开发 NPU 软件栈的环境方案，**尽量不用 Docker**。

---

## 一、核心原则

```
尽量不用 Docker:
  ├── 日常开发: venv / conda (轻量, 每人自己管)
  ├── 依赖管理: requirements.txt (锁定版本)
  ├── 代码共享: Git (不需要容器)
  └── CI/CD: 简单脚本 (不需要 Docker)

只在必要时用 Docker:
  └── CI/CD 自动化 (可选, 后期再加)
```

---

## 二、每人本地环境 (venv)

### 2.1 一次性设置

```bash
# 1. 克隆仓库
git clone https://github.com/andyzhenghome/npu-sw-stack.git
cd npu-sw-stack

# 2. 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 3. 安装依赖 (锁定版本)
pip install -r requirements.txt

# 4. 验证
python3 tests/test_integration.py
```

### 2.2 requirements.txt

```txt
# requirements.txt — 锁定版本, 保证团队一致
torch==2.4.0
triton==3.0.0
numpy==1.26.0
pyelftools==0.30
vllm==0.6.0  # 可选, 后期集成
```

### 2.3 日常开发

```bash
# 进入项目
cd npu-sw-stack
source .venv/bin/activate

# sim 模式 (不需要任何特殊环境)
python3 tests/test_integration.py
python3 examples/01_pytorch_custom_op/custom_add_op.py

# qemu 模式 (需要 QEMU, 系统安装即可)
qemu-system-riscv64 -M virt -kernel soc_kernel \
    -device ivshmem,shm=npu_shm,size=0x10000000 -nographic &
python3 -c "from runtime.npu_runtime import NPURuntime; rt = NPURuntime.instance(mode='qemu'); rt.init_device()"

# hw 模式 (需要 KMD, host 上加载)
sudo insmod npu_kmd.ko
python3 -c "from runtime.npu_runtime import NPURuntime; rt = NPURuntime.instance(mode='hw'); rt.init_device()"
```

---

## 三、团队一致性保证 (不用 Docker)

### 3.1 依赖锁定

```
项目根目录:
├── requirements.txt      ← 锁定版本 (pip freeze > requirements.txt)
├── requirements-dev.txt  ← 开发依赖 (pytest, flake8)
└── .python-version       ← Python 版本 (3.10)
```

```bash
# 锁定当前环境
pip freeze > requirements.txt

# 新人入职
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3.2 Python 版本统一

```txt
# .python-version (pyenv 用)
3.10.14
```

```bash
# 用 pyenv 管理 Python 版本
pyenv install 3.10.14
pyenv local 3.10.14
python3 --version  # 3.10.14
```

### 3.3 代码风格统一

```ini
# setup.cfg
[flake8]
max-line-length = 120
exclude = .git,__pycache__

[pylint]
max-line-length = 120
```

```bash
# 提交前检查
flake8 examples/ runtime/ tests/
python3 -m py_compile examples/01_pytorch_custom_op/custom_add_op.py
```

---

## 四、CI/CD (最简方案, 不用 Docker)

### 4.1 GitHub Actions (用 runner, 不用 Docker)

```yaml
# .github/workflows/ci.yml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'

      - name: Install deps
        run: |
          python3 -m venv .venv
          source .venv/bin/activate
          pip install -r requirements.txt
          pip install flake8 pytest

      - name: Lint
        run: |
          source .venv/bin/activate
          flake8 examples/ runtime/ tests/

      - name: Test
        run: |
          source .venv/bin/activate
          python3 tests/test_integration.py
```

### 4.2 简单脚本 (手动 CI)

```bash
# scripts/ci.sh — 手动跑 CI
#!/bin/bash
set -e

echo "=== Lint ==="
flake8 examples/ runtime/ tests/

echo "=== Test ==="
python3 tests/test_integration.py

echo "=== All passed ==="
```

---

## 五、协作流程 (不用 Docker)

### 5.1 分支策略

```
main          ← 稳定, CI 通过才能合并
  ↓
feature/*     ← 功能开发
  ↓
dev           ← 集成测试
```

### 5.2 提交规范

```
<type>: <description>

feat: add NPU GEMM kernel
fix: semaphore timeout in qemu mode
docs: update KMD guide
test: add integration test for MCU task
```

### 5.3 代码审查

```
1. 从 main 拉 feature 分支
2. 本地跑 scripts/ci.sh
3. 提 Pull Request
4. CI 自动跑 (GitHub Actions)
5. 至少 1 人 review
6. 合并到 dev → 集成测试
7. 合并到 main
```

---

## 六、不同开发者的环境差异处理

| 差异 | 解决方案 | 不用 Docker |
|------|---------|------------|
| Python 版本不同 | `.python-version` + pyenv | ✓ |
| 依赖版本不同 | `requirements.txt` 锁定 | ✓ |
| OS 不同 (Ubuntu/Debian) | 代码兼容, 依赖用 pip | ✓ |
| QEMU 版本不同 | 文档指定最低版本 | ✓ |
| KMD 内核版本不同 | 文档注明兼容内核 | ✓ |

**只有一种情况需要 Docker**: CI/CD 自动化runner需要隔离环境时。但用 GitHub Actions 的 `setup-python` 就够, 不需要 Docker。

---

## 七、总结

```
不用 Docker 的团队协作:
  ├── venv + requirements.txt → 依赖一致
  ├── pyenv + .python-version → Python 版本一致
  ├── Git + PR + CI → 代码流程
  └── flake8 + scripts/ci.sh → 质量保证

好处:
  ├── 简单, 新人 5 分钟上手
  ├── 轻量, 不占磁盘
  ├── KMD 开发不受限 (直接在 host)
  └── qemu 模式直接跑 (不需要容器)
```

**结论: 团队协作不需要 Docker。venv + Git + CI 脚本就够了。**
