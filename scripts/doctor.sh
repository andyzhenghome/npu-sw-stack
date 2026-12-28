#!/bin/bash
# 依赖体检包装: 自动激活 venv (若存在) 后调用 doctor.py
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"

VENV_DIR="${NPU_VENV:-${HOME}/npu-env}"
if [ -f "${VENV_DIR}/bin/activate" ]; then
    # shellcheck disable=SC1091
    . "${VENV_DIR}/bin/activate"
    PYTHON_BIN="python"
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/doctor.py" "$@"
