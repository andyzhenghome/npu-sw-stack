#!/usr/bin/env python3
"""
依赖体检 (doctor)

回答三个问题:
  1. 解释器和依赖装上了没有? 版本和 requirements.txt 的锁定一致吗?
  2. Triton 能用吗 (有没有 GPU 驱动 / kernel 用例会不会被 SKIP)?
  3. 共享 Runtime 能起来吗 (导入 + GEMM 冒烟)?

退出码: 0 = 没有 FAIL; 1 = 至少一项 FAIL
"""

import os
import re
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# requirements.txt 锁定的轮子覆盖的解释器区间
PY_MIN = (3, 10)
PY_MAX = (3, 12)

PASSED = 0
WARNED = 0
FAILED = 0


def ok(msg):
    global PASSED
    PASSED += 1
    print(f"  PASS  {msg}")


def warn(msg):
    global WARNED
    WARNED += 1
    print(f"  WARN  {msg}")


def fail(msg):
    global FAILED
    FAILED += 1
    print(f"  FAIL  {msg}")


def read_pins():
    """解析 requirements.txt 的 Name==version 行"""
    pins = {}
    path = os.path.join(PROJECT_DIR, "requirements.txt")
    if not os.path.exists(path):
        return pins
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line or line.startswith("-"):
                continue
            m = re.match(r"([A-Za-z0-9_.\-]+)==([0-9][^\s;]*)", line)
            if m:
                pins[m.group(1).lower()] = m.group(2)
    return pins


def base_version(version: str) -> str:
    """2.4.0+cpu -> 2.4.0"""
    return version.split("+", 1)[0]


def check_python():
    print("[解释器]")
    ver = sys.version_info[:2]
    print(f"  Python {sys.version.split()[0]}  ({sys.executable})")
    if PY_MIN <= ver <= PY_MAX:
        ok(f"版本 {ver[0]}.{ver[1]} 在锁定区间 {PY_MIN[0]}.{PY_MIN[1]}"
           f"-{PY_MAX[0]}.{PY_MAX[1]}")
    else:
        warn(f"版本 {ver[0]}.{ver[1]} 不在锁定区间 "
             f"{PY_MIN[0]}.{PY_MIN[1]}-{PY_MAX[0]}.{PY_MAX[1]} "
             "(用 --unpinned 安装属预期, 版本不保证与 requirements.txt 一致)")


def check_packages(pins):
    print("[依赖]")
    modules = [
        ("numpy", "numpy"),
        ("torch", "torch"),
        ("triton", "triton"),
        ("pyelftools", "elftools"),
    ]
    for dist_name, module_name in modules:
        pin = pins.get(dist_name)
        try:
            mod = __import__(module_name)
            version = getattr(mod, "__version__", "?")
        except ImportError as exc:
            fail(f"{dist_name} 未安装 ({type(exc).__name__})"
                 + (f", 期望 {pin}" if pin else ""))
            continue

        if pin is None:
            ok(f"{dist_name} {version} (未锁定)")
        elif base_version(str(version)) == base_version(pin):
            ok(f"{dist_name} {version} (锁定 {pin})")
        else:
            warn(f"{dist_name} {version} 与锁定版本 {pin} 不一致 "
                 "(可能用了 --unpinned 或 vLLM 覆盖)")


def check_torch_backend():
    print("[PyTorch]")
    try:
        import torch
    except ImportError:
        fail("torch 未安装, 跳过 PyTorch 检查")
        return

    if "+cpu" in torch.__version__ or not torch.cuda.is_available():
        ok("CPU 构建 (测试不需要 GPU)")
    else:
        ok(f"CUDA 可用 ({torch.cuda.get_device_name(0)})")

    try:
        import torch.library  # noqa: F401
        torch.library.define("doctor::probe", "(Tensor a) -> Tensor")
        ok("torch.library.define 可用 (ATen schema)")
    except Exception as exc:  # noqa: BLE001
        fail(f"torch.library.define 不可用: {type(exc).__name__}: {exc}")


def check_triton():
    print("[Triton]")
    try:
        import triton  # noqa: F401
    except ImportError:
        fail("triton 未安装 (examples/02 会失败)")
        return

    try:
        from triton.runtime import driver
        driver.active.get_current_device()
        ok("有可用 GPU 驱动, kernel 用例会真正执行")
    except Exception:  # noqa: BLE001
        warn("没有可用 Triton 驱动 (纯 CPU 机器) → examples/02 的 kernel 用例会 SKIP")
        print("        (RISC-V codegen 部分仍会验证, 这不算失败)")


def check_runtime():
    print("[共享 Runtime]")
    runtime_dir = os.path.join(PROJECT_DIR, "runtime")
    if runtime_dir not in sys.path:
        sys.path.insert(0, runtime_dir)

    try:
        from npu_runtime import NPURuntime
    except Exception as exc:  # noqa: BLE001
        fail(f"导入 npu_runtime 失败: {type(exc).__name__}: {exc}")
        return

    try:
        import numpy as np
    except ImportError:
        warn("numpy 缺失, 跳过 GEMM 冒烟")
        return

    try:
        rt = NPURuntime.instance("sim")
        a = np.arange(16, dtype=np.float32).reshape(4, 4)
        b = np.eye(4, dtype=np.float32)
        c = rt.gemm(a, b)
        if np.allclose(c, a):
            ok(f"单例 + GEMM 冒烟通过 ({rt.get_device_name()}, "
               f"{rt.get_total_memory() // 1024 // 1024} MB LPDDR)")
        else:
            fail("GEMM 冒烟结果不正确")
    except Exception as exc:  # noqa: BLE001
        fail(f"GEMM 冒烟失败: {type(exc).__name__}: {exc}")


def main():
    print("=" * 60)
    print("  NPU Software Stack - Doctor")
    print("=" * 60)

    pins = read_pins()
    check_python()
    print("")
    check_packages(pins)
    print("")
    check_torch_backend()
    print("")
    check_triton()
    print("")
    check_runtime()

    print("")
    print("-" * 60)
    print(f"  结果: {PASSED} 通过 / {WARNED} 警告 / {FAILED} 失败")
    if FAILED:
        print("  修复建议: bash scripts/setup_env.sh   (或 bash scripts/setup_env.sh --unpinned)")
    print("-" * 60)
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
