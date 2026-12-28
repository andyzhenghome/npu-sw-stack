#!/bin/bash
# =============================================================================
# 运行所有测试
# =============================================================================
# 依赖缺失时给出可执行提示 (而不是刷一堆 FAIL); 目标解释器可用 PYTHON= 指定。
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo "  NPU Software Stack - Test Suite"
echo "============================================"

# 激活虚拟环境
VENV_DIR="${NPU_VENV:-${HOME}/npu-env}"
if [ -f "${VENV_DIR}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
fi

PYTHON_BIN="${PYTHON:-python3}"

# 依赖预检: 缺依赖时一句话说清楚怎么修
if ! "${PYTHON_BIN}" - <<'PY' >/dev/null 2>&1
import numpy  # noqa: F401
import torch  # noqa: F401
import triton  # noqa: F401
PY
then
    echo ""
    echo "ERROR: 当前解释器缺少 numpy / torch / triton"
    echo "       解释器: $("${PYTHON_BIN}" -c 'import sys; print(sys.executable)' 2>/dev/null || echo "?")"
    echo ""
    echo "  修复:"
    echo "    bash scripts/setup_env.sh            # 装环境 (Python 3.10-3.12)"
    echo "    bash scripts/setup_env.sh --unpinned # 新版 Python 用最新轮子"
    echo "    source ${VENV_DIR}/bin/activate      # 装完激活"
    echo "    bash scripts/doctor.sh               # 体检"
    exit 1
fi

echo "Python: $("${PYTHON_BIN}" -c 'import sys; print(sys.version.split()[0], "->", sys.executable)')"

PASS=0
FAIL=0

run_test() {
    local name="$1"
    local script="$2"
    echo ""
    echo "--- Running: $name ---"
    if ${PYTHON_BIN} "$script" 2>&1; then
        echo "PASS: $name"
        PASS=$((PASS + 1))
    else
        echo "FAIL: $name"
        FAIL=$((FAIL + 1))
    fi
}

run_inline_test() {
    local name="$1"
    local code="$2"
    echo ""
    echo "--- Running: $name ---"
    if ${PYTHON_BIN} -c "$code" 2>&1; then
        echo "PASS: $name"
        PASS=$((PASS + 1))
    else
        echo "FAIL: $name"
        FAIL=$((FAIL + 1))
    fi
}

# 0. 共享 Runtime 集成测试 (三层共享一套 Runtime)
run_test "Shared Runtime Integration" \
    "${PROJECT_DIR}/tests/test_integration.py"

# 1. PyTorch 自定义算子
run_test "PyTorch Custom Op" \
    "${PROJECT_DIR}/examples/01_pytorch_custom_op/custom_add_op.py"

# 2. Triton Kernel (无 GPU 驱动时自动 SKIP)
run_test "Triton Matmul Kernel" \
    "${PROJECT_DIR}/examples/02_triton_kernel/matmul_kernel.py"

run_test "Triton Attention Kernel" \
    "${PROJECT_DIR}/examples/02_triton_kernel/attention_kernel.py"

# 3. PCIe Backend
run_inline_test "PCIe Backend (import test)" "
import sys
sys.path.insert(0, '${PROJECT_DIR}/examples/03_pcie_backend')
from pcie_device import PCIeDevice
from npu_memory import NPUMemoryManager
from npu_executor import NPUExecutor

# 冒烟测试: DTCM 分配 + H2D/D2H 往返
import numpy as np
dev = PCIeDevice(mode='sim')
mem = NPUMemoryManager(dev)
data = np.arange(64, dtype=np.float32)
addr = mem.copy_tensor_to_npu(data)
assert np.allclose(mem.copy_tensor_from_npu(addr, data.shape, data.dtype), data)
print('PCIe backend modules imported and exercised successfully')
"

# 4. vLLM Integration
run_inline_test "vLLM Integration (import test)" "
import sys
sys.path.insert(0, '${PROJECT_DIR}/examples/04_vllm_integration')
from coralnpu_worker import NPUWorker
from coralnpu_model_runner import NPUModelRunner
print('vLLM integration modules imported successfully')
"

# 5. DeepSeek E2E
run_test "DeepSeek E2E" \
    "${PROJECT_DIR}/examples/05_deepseek_e2e/run_inference.py"

# 汇总
echo ""
echo "============================================"
echo "  Results: ${PASS} passed, ${FAIL} failed"
echo "============================================"

if [ $FAIL -gt 0 ]; then
    exit 1
fi
