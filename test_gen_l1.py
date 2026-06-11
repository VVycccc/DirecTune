"""Generator-only test on selected Level 1 problems (memory-safe subset).

Usage:
    cd /home/wangyichen/accelopt-triton
    CUDA_VISIBLE_DEVICES=0 /home/wangyichen/miniconda3/envs/forge/bin/python3 test_gen_l1.py
"""

import asyncio
import json
import sys
import yaml
from pathlib import Path

from triton_backend import Problem, load_problem, benchmark as bench_ref
from generator import generate_kernel

# Memory-safe test set: all fit in < 1 GB
TEST_PROBLEMS = [
    # === matmul 类 (最可靠) ===
    ("01_square_matrix_multiplication", "gemm", "标准矩阵乘法 4096×4096 (256 MB)"),
    ("02_standard_matrix_multiplication", "gemm", "标准矩阵乘法 8192×8192 (256 MB)"),
    ("16_matmul_with_transposed_a", "gemm", "A 转置矩阵乘法 A.T × B (256 MB)"),
    ("07_matmul_with_small_k_dimension", "gemm_small_k", "矩阵乘法 K=1 极端边界 8128×1 (25 MB)",
     "BLOCK_K 必须 ≤ K (即 1)，不要用 tl.dot 因为 K=1 太小。直接用逐元素乘法累加。"),
    # === element-wise 类 ===
    ("88_mingptnewgelu", "elementwise", "MiniGPT GELU 近似 [8192,8192] (256 MB)"),
    # === loss 类 ===
    ("98_kldivloss", "loss", "KL Divergence Loss (scalar inputs)"),
    ("100_hingeloss", "loss", "Hinge Loss [32768,32768] (4 GB)"),
]

# Known reference bugs in KernelBench Level 1
REFERENCE_PATCHES = {
    "36_rmsnorm": ("self.eps", "1e-5"),
    "36_rmsnorm": ("self.eps", "1e-5"),
}


def patch_reference(name: str, ref: str) -> str:
    """Fix known KernelBench reference bugs."""
    if "self." in ref:
        print(f"  ⚠  Reference contains 'self.' — patching to remove")
        ref = ref.replace("self.eps", "1e-5")
    return ref


def build_plan(problem: Problem, category: str, desc: str, extra_hint: str = "") -> str:
    """Build an optimization plan string for a Level 1 problem."""
    lines = [
        f"从零实现一个 Triton kernel: {problem.name}",
        f"算子类型: {category}",
        f"描述: {desc}",
        "",
        "## 张量形状",
    ]
    for inp in problem.inputs:
        shape = inp.get("shape")
        shape_str = "scalar" if shape is None else repr(shape)
        lines.append(f"- 输入 {inp.get('name', 'x')}: {shape_str} ({inp.get('dtype', 'float32')})")
    for out in problem.outputs:
        shape = out.get("shape")
        shape_str = "scalar" if shape is None else repr(shape)
        lines.append(f"- 输出 {out.get('name', 'output')}: {shape_str} ({out.get('dtype', 'float32')})")
    lines.append("")

    ref = patch_reference(problem.name, problem.reference.strip())
    lines.append("## 参考实现 (PyTorch)")
    lines.append("```python")
    lines.append(ref)
    lines.append("```")
    lines.append("")

    lines.append("## Triton 实现要点")
    if category == "gemm":
        lines.append("- 使用 tl.dot(a, b, allow_tf32=True) 利用 Tensor Core")
        lines.append("- 2D tiling: BLOCK_M, BLOCK_N, BLOCK_K")
        lines.append("- shared memory 必须 < 99KB。例如 BLOCK_M=128 BLOCK_N=128 BLOCK_K=32 → ~65KB")
    elif category == "gemm_small_k":
        lines.append("- K=1 极小，不能用 tl.dot（需要 BLOCK_K≥16）")
        lines.append("- 改为逐元素乘法: 每个 thread 加载 A 的一个元素 × B 的同行元素，累加到 C")
        lines.append("- 使用 2D grid 直接覆盖 M×N，BLOCK_M=128, BLOCK_N=128 即可")
    elif category == "elementwise":
        lines.append("- 逐元素操作，使用 1D grid 并行（BLOCK_SIZE=1024）")
        lines.append("- 融合 load → compute → store 在同一个 kernel")
    elif category == "norm":
        lines.append("- 先计算均值和方差统计量，再归一化")
        lines.append("- 对 spatial 维度归约，保持 batch/channel 维度")
        lines.append("- 多级归约策略确保数值稳定性")
    elif category == "loss":
        lines.append("- 先计算 log_softmax，再计算负对数似然")
        lines.append("- 沿 class 维度归约取 mean")
    lines.append("- run() 入口签名与参考实现严格一致（参数名、顺序相同）")
    lines.append("- 只输出一个 ```python 代码块")
    lines.append("")

    if extra_hint:
        lines.append(f"## 特别提示\n{extra_hint}\n")

    return "\n".join(lines)


async def test_one(name: str, category: str, desc: str, config: dict,
                  extra_hint: str = "") -> dict | None:
    """Run Generator on one problem."""
    json_path = f"problems/kb_level1/{name}.json"
    problem = load_problem(json_path)

    # Patch known reference bugs in the Problem object (affects validation)
    if "self." in problem.reference:
        print(f"  ⚠  Reference contains 'self.' — patching in Problem object")
        problem.reference = problem.reference.replace("self.eps", "1e-5")

    # Read initial code (for prompt only, not validation)
    initial_path = f"problems/kb_level1/{name}_initial.py"
    with open(initial_path) as f:
        baseline_code = f.read()

    plan = build_plan(problem, category, desc, extra_hint)

    print(f"\n{'='*60}")
    print(f"Testing: {name} ({category})")

    # Estimate memory
    total_elements = 0
    for inp in problem.inputs:
        shape = inp.get("shape")
        if shape:
            s = 1
            for d in shape:
                s *= d
            total_elements += s
    for out in problem.outputs:
        shape = out.get("shape")
        if shape:
            s = 1
            for d in shape:
                s *= d
            total_elements += s
    est_gb = total_elements * 4 / 1024**3
    print(f"  Estimated memory: {est_gb:.2f} GB")

    # Benchmark baseline
    print("  Profiling baseline...")
    try:
        import torch
        baseline_fn, _ = __import__('triton_backend', fromlist=['compile_triton']).compile_triton(baseline_code)
        if baseline_fn:
            inputs = []
            for spec in problem.inputs:
                shape, _ = __import__('triton_backend', fromlist=['_normalize_shape'])._normalize_shape(spec.get("shape"))
                dtype = getattr(torch, spec["dtype"])
                if shape is None:
                    t = torch.randn((), dtype=dtype, device="cuda")
                else:
                    t = torch.randn(*shape, dtype=dtype, device="cuda")
                inputs.append(t)
            baseline_lat = bench_ref(baseline_fn, *inputs)
            print(f"  Baseline latency: {baseline_lat:.4f} ms")
        else:
            baseline_lat = None
            print("  Baseline: skipped (not a standalone function)")
    except Exception as e:
        baseline_lat = None
        print(f"  Baseline profiling skipped: {e}")
    finally:
        import torch
        torch.cuda.empty_cache()

    try:
        result = await generate_kernel(
            problem=problem,
            baseline_code=baseline_code,
            optimization_plan=plan,
            config=config,
        )
        if result and baseline_lat:
            speedup = baseline_lat / result["latency_ms"] if result.get("latency_ms") else 0
            print(f"  Speedup vs baseline: {speedup:.2f}x")
        return result
    except Exception as e:
        print(f"  Exception: {e}")
        import traceback
        traceback.print_exc()
        return None


async def main():
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("AccelOpt-Triton Generator Test — Level 1 (GPU-safe subset)")
    print(f"Mode: {config.get('gen_mode', 'v3')}, Workers: {config.get('gen_workers', 1)}")
    frontend = config.get("model_frontend", config["model"])
    print(f"Model: {frontend['model']} @ {frontend['url']}")
    print("GPU: RTX 3090 (24GB), CUDA_VISIBLE_DEVICES=0")
    print("=" * 60)

    results = {}
    for name, category, desc, *rest in TEST_PROBLEMS:
        extra = rest[0] if rest else ""
        result = await test_one(name, category, desc, config, extra_hint=extra)

        if result:
            lat_str = f"{result['latency_ms']:.4f}" if result.get('latency_ms') else "N/A"
            print(f"\n  ✓ PASSED: {name}")
            print(f"    latency: {lat_str} ms")
            print(f"    refinement rounds: {result['refinement_rounds']}")
            print(f"    code length: {len(result['code'])} chars")
            results[name] = {
                "status": "passed",
                "latency_ms": result.get("latency_ms"),
                "refinement_rounds": result["refinement_rounds"],
                "code": result["code"],
            }
        else:
            print(f"\n  ✗ FAILED: {name}")
            results[name] = {"status": "failed"}

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    passed = sum(1 for r in results.values() if r["status"] == "passed")
    print(f"Passed: {passed}/{len(results)}")
    for name, r in results.items():
        status = "✓" if r["status"] == "passed" else "✗"
        extra = f"  {r['latency_ms']:.4f} ms  r{r['refinement_rounds']}" if r["status"] == "passed" else ""
        print(f"  {status} {name}{extra}")

    # Save
    out_dir = Path("output/_test_gen_l1_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json", "w") as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != "code"}
                   for k, v in results.items()}, f, indent=2, ensure_ascii=False)
    for name, r in results.items():
        if r["status"] == "passed":
            (out_dir / f"{name}_gen.py").write_text(r["code"])

    print(f"\nResults saved to: {out_dir}/")


if __name__ == "__main__":
    asyncio.run(main())
