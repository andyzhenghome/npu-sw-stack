"""
集成测试: 验证三层共享 Runtime 架构 (NVIDIA Push Buffer + Semaphore)

覆盖:
1. 共享 Runtime 单例 (PyTorch / vLLM / Triton 三层拿到同一个实例)
2. Host ↔ LPDDR 数据搬运
3. Push buffer 提交 + semaphore 完成通知
4. GEMM 命令流 (Compute Engine) 数值正确性
5. kernel 加载
6. 三层算子层注册 (privateuse1 / vLLM platform / Triton backend)
"""

import sys
import os

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_DIR, "runtime"))
sys.path.insert(0, os.path.join(PROJECT_DIR, "examples/06_shared_runtime"))
sys.path.insert(0, os.path.join(PROJECT_DIR, "examples/03_pcie_backend"))

import numpy as np

from npu_runtime import (  # noqa: E402
    NPURuntime, NPUCommand, OP_MEMCPY, OP_FENCE, ENGINE_COPY, ENGINE_COMPUTE,
)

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
    rt1 = NPURuntime.instance("sim")
    rt2 = NPURuntime.instance("sim")
    rt3 = NPURuntime.instance("sim")

    report("same instance", rt1 is rt2 is rt3, f"ids: {id(rt1)} {id(rt2)}")
    report("device name", rt1.get_device_name() == "npu")
    report("total memory > 0", rt1.get_total_memory() > 0)
    report("free memory > 0", rt1.get_free_memory() > 0)


# ============================================================================
# 2. Runtime 内存管理 (Host ↔ LPDDR)
# ============================================================================

def test_runtime_memory():
    """测试 Host ↔ LPDDR 的数据搬运"""
    print("\nTest: Runtime Memory Management")
    rt = NPURuntime.instance("sim")

    data = np.arange(256, dtype=np.float32)
    addr = rt.copy_tensor_to_npu(data)
    report("LPDDR alloc", addr > 0, f"addr=0x{addr:X}")

    result = rt.copy_tensor_from_npu(addr, data.shape, data.dtype)
    report("data roundtrip", np.array_equal(result, data))

    addr2 = rt.copy_tensor_to_npu(data * 2)
    report("second alloc distinct", addr2 != addr, f"0x{addr:X} 0x{addr2:X}")

    report("alloc_lpddr", rt.alloc_lpddr(64) > 0)

    rt.dump_status()


# ============================================================================
# 3. Push buffer + semaphore (NVIDIA 提交流程)
# ============================================================================

def test_push_buffer_semaphore():
    """测试 push buffer 提交与 semaphore 完成通知"""
    print("\nTest: Push Buffer + Semaphore")
    rt = NPURuntime.instance("sim")

    put_before = rt.put_ptr
    sem = rt.alloc_semaphore()
    report("semaphore in region",
           rt.semaphore_base <= sem.addr < rt.semaphore_base + 0x1000,
           f"addr=0x{sem.addr:X}")
    report("semaphore starts at 0", sem.value == 0)

    # MEMCPY: 一条命令 = 参数块 + semaphore
    src = rt.copy_tensor_to_npu(np.ones(64, dtype=np.float32) * 3.5)
    dst = rt.alloc_lpddr(64 * 4)
    pb = rt._write_param_block([src, dst, 64 * 4])
    cmd = NPUCommand(op=OP_MEMCPY, engine=ENGINE_COPY)
    cmd.set_addr(0, pb)
    cmd.set_addr(1, sem.addr)
    rt.push_command(cmd)

    report("put_ptr advanced", rt.put_ptr > put_before,
           f"0x{put_before:X} → 0x{rt.put_ptr:X}")
    report("front-end consumed", rt.get_ptr == rt.put_ptr,
           f"get=0x{rt.get_ptr:X} put=0x{rt.put_ptr:X}")
    report("semaphore fired", rt.wait_semaphore(sem, timeout_ms=1000),
           f"value={sem.value}")

    copied = rt.copy_tensor_from_npu(dst, (64,), np.float32)
    report("memcpy result", np.allclose(copied, 3.5), f"mean={copied.mean()}")

    # submit_work: 一批命令, 一次 doorbell
    sem2 = rt.alloc_semaphore()
    pb2 = rt._write_param_block([src, dst, 64 * 4])
    cmd2 = NPUCommand(op=OP_MEMCPY, engine=ENGINE_COPY)
    cmd2.set_addr(0, pb2)
    cmd2.set_addr(1, sem2.addr)
    n = rt.submit_work([cmd2, NPUCommand(op=OP_FENCE, engine=ENGINE_COMPUTE)],
                       sem2)
    report("submit_work", n == 2 and sem2.value >= 1, f"n={n}")

    # 非法参数块应被拒绝
    bad = NPUCommand(op=OP_MEMCPY, engine=ENGINE_COPY)
    bad.set_addr(0, 0x10)
    try:
        rt.push_command(bad)
        report("reject bad param block", False, "no error raised")
    except RuntimeError:
        report("reject bad param block", True)


# ============================================================================
# 4. GEMM (Compute Engine) 数值正确性
# ============================================================================

def test_gemm():
    """测试 GEMM 命令流 (fp32 / fp16)"""
    print("\nTest: GEMM via Compute Engine")
    rt = NPURuntime.instance("sim")

    a = np.random.randn(64, 32).astype(np.float32)
    b = np.random.randn(32, 48).astype(np.float32)
    c = rt.gemm(a, b)

    report("output shape", c.shape == (64, 48), f"{c.shape}")
    report("fp32 numerics", np.allclose(c, a @ b, atol=1e-4, rtol=1e-4),
           f"max diff={np.abs(c - a @ b).max():.3e}")
    report("output dtype", c.dtype == np.float32, f"{c.dtype}")

    ah = a.astype(np.float16)
    bh = b.astype(np.float16)
    ch = rt.gemm(ah, bh)
    report("fp16 numerics",
           np.allclose(ch, (ah @ bh).astype(np.float16), atol=1e-2, rtol=1e-2),
           f"dtype={ch.dtype}")


# ============================================================================
# 5. kernel 加载
# ============================================================================

def test_kernel_load():
    """测试 kernel 二进制加载 (Triton backend 用)"""
    print("\nTest: Kernel Load")
    rt = NPURuntime.instance("sim")

    blob = b"\x7fELF" + b"\x00" * 124
    entry = rt.load_kernel(blob)
    report("kernel addr", entry > 0, f"entry=0x{entry:X}")

    back = rt._read_lpddr(entry, len(blob))
    report("kernel bytes", back == blob)


# ============================================================================
# 6. PyTorch privateuse1 (需要 torch)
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

        names = torch._C._dispatch_get_all_op_names()
        ops = {n.split("::", 1)[1] for n in names if n.startswith("npu::")}
        report("ops registered", {"matmul", "rms_norm", "flash_attn"} <= ops,
               f"ops={sorted(ops)}")

        # 注册的算子走共享 Runtime (CPU fallback 可验证数值)
        a = torch.randn(32, 16)
        b = torch.randn(16, 8)
        out = torch.ops.npu.matmul(a, b)
        report("op numerics", torch.allclose(out, a @ b, atol=1e-4),
               f"max diff={(out - a @ b).abs().max():.3e}")
        report("same runtime", runtime is NPURuntime.instance())
    except Exception as e:  # noqa: BLE001
        report("backend registered", False, f"{type(e).__name__}: {e}")


# ============================================================================
# 7. vLLM Platform Plugin
# ============================================================================

def test_vllm_platform():
    """测试 vLLM platform plugin"""
    print("\nTest: vLLM Platform Plugin")
    from vllm_platform import NPUPlatform

    platform = NPUPlatform("sim")
    report("device name", NPUPlatform.get_device_name() == "npu")
    report("total memory", NPUPlatform.get_device_total_memory() > 0)
    report("free memory", NPUPlatform.get_device_free_memory() > 0)
    report("archs", len(NPUPlatform.get_supported_archs()) > 0)
    report("runtime from platform", platform.runtime is NPURuntime.instance())


# ============================================================================
# 8. Triton Hardware Backend
# ============================================================================

def test_triton_backend():
    """测试 Triton hardware backend"""
    print("\nTest: Triton Hardware Backend")
    from triton_backend import NPUTritonBackend, NPUIR

    backend = NPUTritonBackend()
    report("hash", backend.hash() == "npu-v1")
    report("supports matmul/dot", backend.supports("dot"))
    report("supports load", backend.supports("load"))
    report("supports exp (should be False)", not backend.supports("exp"))
    report("runtime from backend", backend.runtime is NPURuntime.instance())

    ir = NPUIR(None)
    ir.add("load", dst=0, addr_reg="a_ptr")
    ir.add("dot", dst=0, src1=0, src2=1)
    ir.add("store", src1=0, addr_reg="c_ptr")

    asm = backend._ir_to_asm(ir, "test_kernel")
    report("asm has vle32", "vle32.v" in asm)
    report("asm has zvt.macc", "zvt.macc" in asm)
    report("asm has vse32", "vse32.v" in asm)


# ============================================================================
# 9. 三层共享同一 Runtime
# ============================================================================

def test_three_layers_shared():
    """验证三层都使用同一个 Runtime, 并且计算结果一致"""
    print("\nTest: Three Layers Share One Runtime")
    from vllm_platform import NPUPlatform
    from triton_backend import NPUTritonBackend

    rt_pytorch = NPURuntime.instance("sim")
    platform = NPUPlatform("sim")
    backend = NPUTritonBackend()

    report("all same instance",
           rt_pytorch is platform.runtime is backend.runtime,
           f"{id(rt_pytorch)} vs {id(platform.runtime)} vs {id(backend.runtime)}")

    a = np.random.randn(8, 4).astype(np.float32)
    b = np.random.randn(4, 6).astype(np.float32)
    reference = a @ b
    report("gemm identical from 3 layers",
           np.allclose(rt_pytorch.gemm(a, b), reference) and
           np.allclose(backend.runtime.gemm(a, b), reference) and
           np.allclose(platform.runtime.gemm(a, b), reference))


# ============================================================================
# 10. 文件结构
# ============================================================================

def test_file_structure():
    print("\nTest: File Structure")
    expected = [
        "runtime/npu_runtime.py",
        "docs/04_shared_runtime_architecture.md",
        "docs/07_command_processor_arch.md",
        "examples/06_shared_runtime/pytorch_privateuse1.py",
        "examples/06_shared_runtime/vllm_platform.py",
        "examples/06_shared_runtime/triton_backend.py",
    ]
    missing = [f for f in expected if not os.path.exists(
        os.path.join(PROJECT_DIR, f))]
    for f in missing:
        print(f"  MISSING: {f}")
    report("shared runtime files exist", not missing)


if __name__ == "__main__":
    print("=" * 60)
    print("  NPU Software Stack - Shared Runtime Tests")
    print("=" * 60)

    test_file_structure()
    test_shared_runtime_singleton()
    test_runtime_memory()
    test_push_buffer_semaphore()
    test_gemm()
    test_kernel_load()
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
