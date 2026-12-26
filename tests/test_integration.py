"""
集成测试: 验证三层共享 Runtime 架构
"""

import sys
import os

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "runtime"))
sys.path.insert(0, os.path.join(PROJECT_DIR, "examples/06_shared_runtime"))
sys.path.insert(0, os.path.join(PROJECT_DIR, "examples/03_pcie_backend"))

_results = {"pass": 0, "fail": 0, "skip": 0}


def report(name, ok, msg=""):
    if ok:
        print(f"  PASSED: {name}")
        _results["pass"] += 1
    else:
        print(f"  FAILED: {name} - {msg}")
        _results["fail"] += 1


def skip(name, msg=""):
    print(f"  SKIPPED: {name} - {msg}")
    _results["skip"] += 1


# ============================================================================
# 1. 共享 Runtime 单例验证
# ============================================================================

def test_shared_runtime_singleton():
    """验证三层获取同一个 Runtime 实例"""
    print("\nTest: Shared Runtime Singleton")
    from coralnpu_runtime import CoralNPURuntime

    rt1 = CoralNPURuntime.instance("sim")
    rt2 = CoralNPURuntime.instance("sim")
    rt3 = CoralNPURuntime.instance("sim")

    report("same instance", rt1 is rt2 is rt3,
           f"ids: {id(rt1)} {id(rt2)} {id(rt3)}")
    report("device name", rt1.get_device_name() == "coralnpu")
    report("total memory > 0", rt1.get_total_memory() > 0)


# ============================================================================
# 2. Runtime 内存管理
# ============================================================================

def test_runtime_memory():
    """测试 Runtime 内存分配和拷贝"""
    print("\nTest: Runtime Memory Management")
    try:
        import numpy as np
    except ImportError:
        skip("numpy not installed", "pip install numpy")
        return

    from coralnpu_runtime import CoralNPURuntime

    rt = CoralNPURuntime.instance("sim")

    # DTCM 分配
    data = np.ones(256, dtype=np.float32)
    addr = rt.copy_tensor_to_npu(data)
    report("DTCM alloc", addr > 0, f"addr=0x{addr:X}")

    # 拷贝回来
    result = rt.copy_tensor_from_npu(addr, (256,), np.float32)
    report("data roundtrip", np.allclose(result, data))

    # DDR 分配
    addr_ddr = rt.copy_tensor_to_npu(data, region="ddr")
    report("DDR alloc", addr_ddr > 0, f"addr=0x{addr_ddr:X}")

    # 状态
    rt.dump_status()


# ============================================================================
# 3. PyTorch privateuse1 (需要 torch)
# ============================================================================

def test_pytorch_privateuse1():
    """测试 PyTorch privateuse1 注册"""
    print("\nTest: PyTorch privateuse1")
    try:
        import torch
    except ImportError:
        skip("PyTorch not installed", "pip install torch")
        return

    try:
        from pytorch_privateuse1 import register_pytorch_backend
        runtime = register_pytorch_backend(mode="sim")
        report("backend registered", True)

        # 检查算子注册
        ops = torch.library.list_names("coralnpu")
        report("ops registered", "matmul" in ops, f"ops={ops}")
    except Exception as e:
        report("backend registered", False, str(e))


# ============================================================================
# 4. vLLM Platform Plugin
# ============================================================================

def test_vllm_platform():
    """测试 vLLM platform plugin"""
    print("\nTest: vLLM Platform Plugin")
    from vllm_platform import CoralNPUPlatform

    report("device name", CoralNPUPlatform.get_device_name() == "coralnpu")
    report("total memory", CoralNPUPlatform.get_device_total_memory() > 0)
    report("archs", len(CoralNPUPlatform.get_supported_archs()) > 0)


# ============================================================================
# 5. Triton Hardware Backend
# ============================================================================

def test_triton_backend():
    """测试 Triton hardware backend"""
    print("\nTest: Triton Hardware Backend")
    from triton_backend import CoralNPUTritonBackend

    backend = CoralNPUTritonBackend()
    report("hash", backend.hash() == "coralnpu-v1")
    report("supports matmul/dot", backend.supports("dot"))
    report("supports load", backend.supports("load"))
    report("supports exp (should be False)", not backend.supports("exp"))

    # IR → 汇编
    from triton_backend import CoralNPUIR
    ir = CoralNPUIR(None)
    ir.add("load", dst=0, addr_reg="a_ptr")
    ir.add("dot", dst=0, src1=0, src2=1)
    ir.add("store", src1=0, addr_reg="c_ptr")

    asm = backend._ir_to_asm(ir, "test_kernel")
    report("asm has vle32", "vle32.v" in asm)
    report("asm has zvt.macc", "zvt.macc" in asm)
    report("asm has vse32", "vse32.v" in asm)


# ============================================================================
# 6. 三层共享同一 Runtime 验证
# ============================================================================

def test_three_layers_shared():
    """验证三层都使用同一个 Runtime"""
    print("\nTest: Three Layers Share One Runtime")
    from coralnpu_runtime import CoralNPURuntime

    # PyTorch 层获取
    rt_pytorch = CoralNPURuntime.instance("sim")

    # vLLM 层获取
    from vllm_platform import CoralNPUPlatform
    platform = CoralNPUPlatform("sim")
    rt_vllm = platform.runtime

    # Triton 层获取
    from triton_backend import CoralNPUTritonBackend
    backend = CoralNPUTritonBackend()
    rt_triton = backend.runtime

    report("all same instance",
           rt_pytorch is rt_vllm is rt_triton,
           f"{id(rt_pytorch)} vs {id(rt_vllm)} vs {id(rt_triton)}")


# ============================================================================
# 7. 文件结构
# ============================================================================

def test_file_structure():
    print("\nTest: File Structure")
    expected = [
        "runtime/coralnpu_runtime.py",
        "docs/04_shared_runtime_architecture.md",
        "examples/06_shared_runtime/pytorch_privateuse1.py",
        "examples/06_shared_runtime/vllm_platform.py",
        "examples/06_shared_runtime/triton_backend.py",
    ]
    all_ok = True
    for f in expected:
        if not os.path.exists(os.path.join(PROJECT_DIR, f)):
            print(f"  MISSING: {f}")
            all_ok = False
    report("shared runtime files exist", all_ok)


if __name__ == "__main__":
    print("=" * 60)
    print("  NPU Software Stack - Shared Runtime Tests")
    print("=" * 60)

    test_file_structure()
    test_shared_runtime_singleton()
    test_runtime_memory()
    test_pytorch_privateuse1()
    test_vllm_platform()
    test_triton_backend()
    test_three_layers_shared()

    print(f"\n{'=' * 60}")
    print(f"  Results: {_results['pass']} passed, "
          f"{_results['fail']} failed, "
          f"{_results['skip']} skipped")
    print(f"{'=' * 60}")

    sys.exit(0 if _results["fail"] == 0 else 1)
