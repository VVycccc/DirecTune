"""对拍主驱动：accelopt-triton v5（生成+search）vs 原始 AKG（纯生成+profile）。

对每道 problem:
  baseline : bench_baseline(problem) 测 PyTorch reference 延迟（accelopt CUDA event）
  AKG 侧   : subprocess 跑 akg_compare_test.py（生成+profile）→ akg.json{akg_passed, akg_speedup}
  v5 侧    : subprocess 跑 main.py --rounds 2 --breadth 1 → champion.json{latency_ms}
  v5_speedup = baseline_latency / champion.latency_ms

对比 akg_speedup（AKG do_bench，base/gen 同计时器）vs v5_speedup（accelopt CUDA event，baseline/champion 同计时器）。
两边各自 speedup 内部公平，跨边比 speedup 相对值（不看绝对 ms）。

正确性各自 verifier 判（AKG 2% 超限统计检验 / accelopt l2norm 1e-2），权重机制不同无法干净统一。
断点续跑：跳过 result.json 已存在的题。
"""
import json
import subprocess
import sys
import os
import math
from pathlib import Path

import torch
from triton_backend import load_problem, compile_triton, benchmark, _normalize_shape

ROOT = Path("/home/wangyichen/accelopt-triton")
PROBLEM_DIR = ROOT / "problems/kb_level2"
OUTPUT_ROOT = ROOT / "output/compare"
CONFIG = ROOT / "config.yaml"
PYTHON = sys.executable

PROBLEMS = [
    "14_Gemm_Divide_Sum_Scaling",
    "40_Matmul_Scaling_ResidualAdd",
    "45_Gemm_Sigmoid_LogSumExp",
    "53_Gemm_Scaling_Hardtanh_GELU",
    "55_Matmul_MaxPool_Sum_Scale",
    "63_Gemm_ReLU_Divide",
    "68_Matmul_Min_Subtract",
    "76_Gemm_Add_ReLU",
    "28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply",
    "30_Gemm_GroupNorm_Hardtanh",
    "37_Matmul_Swish_Sum_GroupNorm",
    "99_Matmul_GELU_Softmax",
]
HARD = {"28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply", "30_Gemm_GroupNorm_Hardtanh",
        "37_Matmul_Swish_Sum_GroupNorm", "99_Matmul_GELU_Softmax"}

V5_TIMEOUT = 1800   # 30 min（--rounds 2 --breadth 1，GLM-5.2 推理慢；search_time_budget=1200 早停兜底）
AKG_TIMEOUT = 1500  # 25 min（akg_compare_test 内部 wait_for 1200s）


def _make_inputs(problem, device=0):
    """从 problem.inputs 构造 torch tensor，seed=42 固定（akg/v5 同输入）。"""
    inputs = []
    torch.manual_seed(42)
    for spec in problem.inputs:
        shape, err = _normalize_shape(spec.get("shape"))
        if err or shape is None:
            return None, f"shape {spec.get('shape')}: {err}"
        dtype = getattr(torch, spec.get("dtype", "float32"))
        t = torch.randn(*shape, dtype=dtype, device=device) if shape else torch.randn((), dtype=dtype, device=device)
        inputs.append(t)
    return inputs, None


def bench_baseline(problem, device=0):
    """测 PyTorch reference 的 def run 延迟（accelopt CUDA event）。
    level2 reference 的通用 run()=Model(x) 自载 _weights_path（绝对路径，.pt 已存在）。"""
    fn, err = compile_triton(problem.reference)  # 找 def run
    if fn is None:
        return None, f"compile: {err}"
    inputs, ierr = _make_inputs(problem, device)
    if ierr:
        return None, ierr
    try:
        lat = benchmark(fn, *inputs, warmup=10, reps=100, device=device)
        return lat, None
    except Exception as e:
        return None, f"bench: {e}"
    finally:
        torch.cuda.empty_cache()


def run_akg(name, out_dir):
    """subprocess 跑 AKG 生成+profile（独立进程隔离 CUDA context）。"""
    akg_json = out_dir / "akg.json"
    if akg_json.exists():
        return json.load(open(akg_json))
    with open(out_dir / "akg_run.log", "w") as log:
        try:
            subprocess.run(
                [PYTHON, "akg_compare_test.py", "--problem", name, "--output", str(OUTPUT_ROOT)],
                cwd=str(ROOT), env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
                stdout=log, stderr=subprocess.STDOUT, timeout=AKG_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            pass
    if akg_json.exists():
        return json.load(open(akg_json))
    return {"name": name, "akg_passed": False, "akg_speedup": None, "error": "akg no output"}


def run_v5(name, out_dir):
    """subprocess 跑 v5 main.py（生成+search，--rounds 2 --breadth 1 最小预算）。"""
    v5_dir = out_dir / "v5"
    champion_json = v5_dir / "champion.json"
    if champion_json.exists():
        return json.load(open(champion_json))
    v5_dir.mkdir(parents=True, exist_ok=True)
    with open(v5_dir / "run.log", "w") as log:
        try:
            subprocess.run(
                [PYTHON, "main.py", "--config", str(CONFIG),
                 "--problem", str(PROBLEM_DIR / f"{name}.json"),
                 "--initial", str(PROBLEM_DIR / f"{name}_initial.py"),
                 "--output", str(v5_dir),
                 "--rounds", "2", "--breadth", "1", "--num-samples", "1"],
                cwd=str(ROOT), env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
                stdout=log, stderr=subprocess.STDOUT, timeout=V5_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            pass
    if champion_json.exists():
        return json.load(open(champion_json))
    return {"latency_ms": None, "error": "v5 no champion.json"}


def process_one(name):
    out_dir = OUTPUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    result_json = out_dir / "result.json"
    if result_json.exists():
        print(f"  [skip] {name} (result.json exists)", flush=True)
        return json.load(open(result_json))

    print(f"\n=== {name} ===", flush=True)
    # 1. baseline（PyTorch reference）
    problem = load_problem(str(PROBLEM_DIR / f"{name}.json"))
    baseline_ms, berr = bench_baseline(problem)
    print(f"  baseline: {baseline_ms} ms ({berr or 'ok'})", flush=True)

    # 2. AKG
    akg = run_akg(name, out_dir)
    print(f"  AKG: passed={akg.get('akg_passed')} speedup={akg.get('akg_speedup')} "
          f"err={akg.get('error','none')}", flush=True)

    # 3. v5
    champ = run_v5(name, out_dir)
    v5_lat = champ.get("latency_ms")
    v5_code = champ.get("code", "") or ""
    # v5_passed 必须确认 champion 是真 Triton（含 @triton.jit），而非退化为 PyTorch reference。
    # 退化时 latency = baseline > 0 但没生成内核，是假阳性。
    v5_is_triton = "@triton.jit" in v5_code
    v5_passed = v5_lat is not None and v5_lat > 0 and v5_is_triton
    v5_speedup = (baseline_ms / v5_lat) if (baseline_ms and v5_lat and v5_is_triton) else None
    print(f"  v5: latency={v5_lat} ms triton={v5_is_triton} speedup={v5_speedup} err={champ.get('error','none')}", flush=True)

    result = {
        "name": name,
        "hard": name in HARD,
        "baseline_ms": baseline_ms,
        "baseline_err": berr,
        "akg_passed": bool(akg.get("akg_passed", False)),
        "akg_speedup": akg.get("akg_speedup"),
        "akg_latency_us": akg.get("akg_latency_us"),
        "v5_passed": v5_passed,
        "v5_is_triton": v5_is_triton,
        "v5_latency_ms": v5_lat,
        "v5_speedup": v5_speedup,
        "akg_err": akg.get("error"),
        "v5_err": champ.get("error"),
    }
    with open(result_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    if not xs:
        return None
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def write_report(results):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    n = len(results)
    akg_passed = sum(1 for r in results if r.get("akg_passed"))
    v5_passed = sum(1 for r in results if r.get("v5_passed"))

    # 加速比仅对两边都 passed 且都有 speedup 的题
    both = [r for r in results
            if r.get("akg_passed") and r.get("v5_passed")
            and r.get("akg_speedup") and r.get("v5_speedup")]
    akg_gm = geomean([r["akg_speedup"] for r in both])
    v5_gm = geomean([r["v5_speedup"] for r in both])
    v5_better = sum(1 for r in both if r["v5_speedup"] > r["akg_speedup"])

    L = []
    L.append("# accelopt-triton v5 vs 原始 AKG 对拍报告\n")
    L.append(f"题目数: {n}（{len([r for r in results if not r.get('hard')])} 能生成 + "
             f"{len([r for r in results if r.get('hard')])} 难题追平）\n")

    L.append("## 1. 生成成功率（各自 verifier，口径不同）\n")
    L.append(f"- AKG: **{akg_passed}/{n}** passed（2% 元素超限统计检验）")
    L.append(f"- v5:  **{v5_passed}/{n}** passed（l2norm rel_tol，level2 1e-2）")
    align = "✓ 对齐" if v5_passed >= akg_passed else "✗ v5 < AKG"
    L.append(f"- **对齐判定: {align}**（v5 ≥ AKG ?）\n")

    L.append("## 2. 难题追平（AKG 历史 passed、v5 历史失败）\n")
    L.append("| 题目 | AKG | v5 |")
    L.append("|------|-----|-----|")
    for r in results:
        if r.get("hard"):
            L.append(f"| {r['name']} | {'✓' if r.get('akg_passed') else '✗'} | {'✓' if r.get('v5_passed') else '✗'} |")
    L.append("")

    L.append("## 3. 加速比（各自 speedup，仅两边都 passed 的题）\n")
    if akg_gm and v5_gm:
        L.append(f"共 {len(both)} 题。几何平均 speedup: **AKG={akg_gm:.2f}×  v5={v5_gm:.2f}×  "
                 f"→ v5 提升 {v5_gm/akg_gm:.2f}×**")
    else:
        L.append(f"共 {len(both)} 题两边都 passed（不足算 geomean）")
    L.append(f"v5 > AKG 的题: **{v5_better}/{len(both)}**\n")
    L.append("| 题目 | baseline_ms | akg_speedup | v5_speedup | v5/akg |")
    L.append("|------|-------------|-------------|------------|--------|")
    for r in both:
        ratio = r["v5_speedup"] / r["akg_speedup"] if r["akg_speedup"] else None
        L.append(f"| {r['name']} | {r.get('baseline_ms')} | {r['akg_speedup']:.2f} | "
                 f"{r['v5_speedup']:.2f} | {ratio:.2f} |")
    L.append("")

    L.append("## 4. 全部明细\n")
    L.append("| 题目 | baseline_ms | AKG✓ | akg_speedup | v5✓ | v5_speedup |")
    L.append("|------|-------------|------|-------------|-----|------------|")
    for r in results:
        L.append(f"| {r['name']} | {r.get('baseline_ms')} | {'✓' if r.get('akg_passed') else '✗'} | "
                 f"{r.get('akg_speedup')} | {'✓' if r.get('v5_passed') else '✗'} | {r.get('v5_speedup')} |")

    md = "\n".join(L)
    (OUTPUT_ROOT / "report.md").write_text(md)
    (OUTPUT_ROOT / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n=== 报告: {OUTPUT_ROOT/'report.md'} ===")
    print(md)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    for i, name in enumerate(PROBLEMS):
        print(f"\n##### [{i+1}/{len(PROBLEMS)}] {name} #####", flush=True)
        try:
            results.append(process_one(name))
        except Exception as e:
            print(f"  [fatal] {name}: {e}")
            results.append({"name": name, "hard": name in HARD, "akg_passed": False,
                            "v5_passed": False, "error": str(e)[:200]})
    write_report(results)


if __name__ == "__main__":
    main()
