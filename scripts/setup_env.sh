#!/bin/bash
# =============================================================================
# NPU Software Stack - 环境安装脚本
# =============================================================================
# 安装 PyTorch, Triton, vLLM 及依赖
# =============================================================================

set -e

echo "============================================"
echo "  NPU Software Stack - Environment Setup"
echo "============================================"

# 1. 系统依赖
echo ""
echo "[1/5] Installing system dependencies..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
    python3-pip \
    python3-venv \
    build-essential \
    cmake \
    git \
    wget \
    2>/dev/null || true

# 2. Python 虚拟环境
echo ""
echo "[2/5] Creating Python virtual environment..."
VENV_DIR="${HOME}/npu-env"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
echo "Virtual environment: $VENV_DIR"

# 3. PyTorch (CPU 模式)
echo ""
echo "[3/5] Installing PyTorch (CPU)..."
pip install --upgrade pip -q
pip install torch --index-url https://download.pytorch.org/whl/cpu -q
python3 -c "import torch; print(f'  PyTorch {torch.__version__} installed')"

# 4. Triton
echo ""
echo "[4/5] Installing Triton..."
pip install triton --pre --index-url https://download.pytorch.org/whl/nightly/cpu -q 2>/dev/null || {
    echo "  WARNING: Triton nightly not available, trying stable..."
    pip install triton -q 2>/dev/null || echo "  Triton not available (expected on non-NVIDIA systems)"
}
python3 -c "import triton; print(f'  Triton {triton.__version__} installed')" 2>/dev/null || echo "  Triton not installed (OK for learning)"

# 5. 其他依赖
echo ""
echo "[5/5] Installing other dependencies..."
pip install numpy pyelftools -q
pip install vllm -q 2>/dev/null || echo "  vLLM not installed (OK for learning)"

# 6. 验证
echo ""
echo "============================================"
echo "  Verification"
echo "============================================"
python3 -c "
import torch
print(f'  torch:      {torch.__version__}')
try:
    import triton
    print(f'  triton:     {triton.__version__}')
except:
    print('  triton:     not installed')
try:
    import vllm
    print(f'  vllm:       {vllm.__version__}')
except:
    print('  vllm:       not installed')
import numpy
print(f'  numpy:      {numpy.__version__}')
print()
print('  Environment ready!')
"

echo ""
echo "============================================"
echo "  Setup complete!"
echo "  Activate with: source ${HOME}/npu-env/bin/activate"
echo "============================================"
