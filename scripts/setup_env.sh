#!/bin/bash
# =============================================================================
# NPU Software Stack — 环境安装 (唯一入口)
# =============================================================================
# 做四件事: 检查解释器版本 → 装系统依赖(可选) → 建 venv →
#           按 requirements.txt 安装锁定版本 → 体检
#
# 用法: bash scripts/setup_env.sh [选项]   (--help 查看全部)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

VENV_DIR="${NPU_VENV:-${HOME}/npu-env}"
PYTHON_BIN="${PYTHON:-python3}"

WITH_VLLM=0
UNPINNED=0
USE_VENV=1
WITH_SYSTEM=1

usage() {
    cat <<'USAGE'
用法: bash scripts/setup_env.sh [选项]

  --with-vllm    额外安装 vLLM (可选; 会覆盖 torch 版本, 测试不需要)
  --unpinned     允许在 Python 3.13+ 上使用最新轮子 (版本不再锁定)
  --no-venv      安装到当前解释器 (CI 用)
  --no-system    跳过 apt 系统依赖
  -h, --help     显示本帮助

环境变量:
  PYTHON=python3.12     指定解释器
  NPU_VENV=~/npu-env    虚拟环境路径
  PIP_INDEX_URL=...     PyPI 镜像 (国内建议清华/腾讯/阿里)
USAGE
}

for arg in "$@"; do
    case "$arg" in
        --with-vllm) WITH_VLLM=1 ;;
        --unpinned) UNPINNED=1 ;;
        --no-venv) USE_VENV=0 ;;
        --no-system) WITH_SYSTEM=0 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "未知参数: $arg"; echo; usage; exit 2 ;;
    esac
done

pip_install() { "${PYTHON_BIN}" -m pip install "$@"; }

echo "============================================"
echo "  NPU Software Stack - Environment Setup"
echo "============================================"

# ---------------------------------------------------------------- 1. 解释器
echo ""
echo "[1/4] 解释器检查"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "  ERROR: 找不到解释器 '${PYTHON_BIN}' (用 PYTHON=... 指定)"
    exit 1
fi

PY_VER="$("${PYTHON_BIN}" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
PY_MAJOR="${PY_VER%%.*}"
PY_MINOR="${PY_VER##*.}"

PINNED_OK=0
if [ "${PY_MAJOR}" -eq 3 ] && [ "${PY_MINOR}" -ge 10 ] && [ "${PY_MINOR}" -le 12 ]; then
    PINNED_OK=1
fi

echo "  ${PYTHON_BIN} -> Python ${PY_VER}"

if [ "${PINNED_OK}" -eq 0 ]; then
    if [ "${UNPINNED}" -eq 1 ]; then
        echo "  WARNING: requirements.txt 只覆盖 Python 3.10-3.12,"
        echo "           当前 Python ${PY_VER} 将安装最新轮子 (版本不再锁定)"
    else
        echo "  ERROR: 当前 Python ${PY_VER} 不在支持区间"
        echo ""
        echo "  requirements.txt 锁定的轮子只提供到 cp312:"
        echo "      torch==2.4.0 / triton==3.0.0 / numpy==1.26.0"
        echo ""
        echo "  三种解法:"
        echo "    1. 换 Python 3.12 (推荐):"
        echo "         Ubuntu 24.04 自带:  PYTHON=python3.12 bash scripts/setup_env.sh"
        echo "         Ubuntu 22.04:       sudo add-apt-repository ppa:deadsnakes/ppa"
        echo "                             sudo apt install python3.12 python3.12-venv"
        echo "         pyenv / conda:      pyenv install 3.12 && pyenv local 3.12"
        echo "    2. 用当前解释器 + 最新轮子 (版本不锁定, 但能跑):"
        echo "         bash scripts/setup_env.sh --unpinned"
        echo "    3. 显式指定其他解释器:"
        echo "         PYTHON=/usr/bin/python3.12 bash scripts/setup_env.sh"
        exit 1
    fi
elif [ "${UNPINNED}" -eq 1 ]; then
    echo "  提示: Python ${PY_VER} 在锁定区间内, 仍按锁定版本安装"
fi

# ------------------------------------------------------- 2. 系统依赖 (可选)
echo ""
echo "[2/4] 系统依赖"

if [ "${WITH_SYSTEM}" -eq 0 ]; then
    echo "  [skip] --no-system"
elif ! command -v apt-get >/dev/null 2>&1; then
    echo "  [skip] 非 apt 系统 (macOS / 其他发行版), 请自行确保 venv 可用"
elif sudo -n true 2>/dev/null || { [ -t 0 ] && sudo -v 2>/dev/null; }; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq python3-venv build-essential git >/dev/null
    echo "  已确认: python3-venv build-essential git"
else
    echo "  [skip] 没有可用 sudo; 若缺 venv 请手动执行:"
    echo "         sudo apt-get install -y python3-venv build-essential"
fi

# ------------------------------------------------------------- 3. 虚拟环境
echo ""
echo "[3/4] 虚拟环境"

if [ "${USE_VENV}" -eq 1 ]; then
    if [ ! -d "${VENV_DIR}" ]; then
        if ! "${PYTHON_BIN}" -m venv "${VENV_DIR}"; then
            echo "  ERROR: 创建 venv 失败; 请安装 python${PY_VER}-venv"
            echo "         sudo apt-get install -y python${PY_VER}-venv"
            exit 1
        fi
        echo "  已创建 ${VENV_DIR}"
    else
        echo "  复用已有 ${VENV_DIR}"
    fi
    # shellcheck disable=SC1091
    . "${VENV_DIR}/bin/activate"
    PYTHON_BIN="python"
    echo "  激活: source ${VENV_DIR}/bin/activate"
else
    echo "  [skip] --no-venv, 使用当前解释器"
fi

# --------------------------------------------------------------- 4. 依赖
echo ""
echo "[4/4] 安装依赖"
echo "  解释器: $("${PYTHON_BIN}" -c 'import sys; print(sys.executable)')"
if [ -n "${PIP_INDEX_URL:-}" ]; then
    echo "  镜像:   ${PIP_INDEX_URL}"
fi

pip_install --upgrade pip -q

if [ "${PINNED_OK}" -eq 1 ]; then
    pip_install -r "${PROJECT_DIR}/requirements.txt" -q
    echo "  已安装锁定版本 (requirements.txt)"
else
    pip_install torch --index-url https://download.pytorch.org/whl/cpu -q
    pip_install triton numpy pyelftools -q
    echo "  已安装最新轮子 (未锁定版本)"
fi

if [ "${WITH_VLLM}" -eq 1 ]; then
    echo "  安装 vLLM (会覆盖 torch 版本, 与锁定版本不一致)"
    pip_install -r "${PROJECT_DIR}/requirements-vllm.txt" -q
fi

# ------------------------------------------------------------------ 5. 体检
echo ""
bash "${SCRIPT_DIR}/doctor.sh"

echo ""
echo "============================================"
echo "  Setup complete"
if [ "${USE_VENV}" -eq 1 ]; then
    echo "  激活环境: source ${VENV_DIR}/bin/activate"
fi
echo "  跑全部测试: bash scripts/run_all_tests.sh"
echo "============================================"
