#!/bin/bash
# =============================================================================
# 运行所有测试
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo "  NPU Software Stack - Test Suite"
echo "============================================"

# 激活虚拟环境
if [ -f "${HOME}/npu-env/bin/activate" ]; then
    source "${HOME}/npu-env/bin/activate"
fi

PASS=0
FAIL=0

run_test() {
    local name="$1"
    local script="$2"
    echo ""
    echo "--- Running: $name ---"
    if python3 "$script" 2>&1; then
        echo "PASS: $name"
        PASS=$((PASS + 1))
    else
        echo "FAIL: $name"
        FAIL=$((FAIL + 1))
    fi
}

# 1. PyTorch 自定义算子
run_test "PyTorch Custom Op" \
    "${PROJECT_DIR}/examples/01_pytorch_custom_op/custom_add_op.py"

# 2. Triton Kernel
run_test "Triton Matmul Kernel" \
    "${PROJECT_DIR}/examples/02_triton_kernel/matmul_kernel.py"

run_test "Triton Attention Kernel" \
    "${PROJECT_DIR}/examples/02_triton_kernel/attention_kernel.py"

# 3. PCIe Backend
echo ""
echo "--- Running: PCIe Backend (import test) ---"
if python3 -c "
import sys
sys.path.insert(0, '${PROJECT_DIR}/examples/03_pcie_backend')
from pcie_device import PCIeDevice
from npu_memory import NPUMemoryManager
from npu_executor import NPUExecutor
print('PCIe backend modules imported successfully')
" 2>&1; then
    echo "PASS: PCIe Backend"
    PASS=$((PASS + 1))
else
    echo "FAIL: PCIe Backend"
    FAIL=$((FAIL + 1))
fi

# 4. vLLM Integration
echo ""
echo "--- Running: vLLM Integration (import test) ---"
if python3 -c "
import sys
sys.path.insert(0, '${PROJECT_DIR}/examples/04_vllm_integration')
from coralnpu_worker import CoralNPUWorker
from coralnpu_model_runner import CoralNPUModelRunner
print('vLLM integration modules imported successfully')
" 2>&1; then
    echo "PASS: vLLM Integration"
    PASS=$((PASS + 1))
else
    echo "FAIL: vLLM Integration"
    FAIL=$((FAIL + 1))
fi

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
