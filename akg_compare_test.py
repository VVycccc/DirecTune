"""AKG 生成 + profile（对拍工作流 AKG 侧）。

改造点（vs 历史 akg_compare_test.py）：
- LangGraphTask 加 task_type="profile"，让 coder_only_workflow 的 verifier 节点跑 run_profile，
  final_state["profile_res"] 即含 gen_time/base_time/speedup（无需手动调 run_profile）。
- 接住 final_state，提取 coder_code + verifier_result + profile_res（历史版本只取 bool，全丢了）。
- 支持 --problem 单题 + --output 目录，每题存 {output}/{P}/akg.json，增量保存断点续跑。

正确性判定：akg_passed = AKG 自己的 verifier_result（2% 元素超限统计检验）。
延迟：akg_speedup = profile_res["speedup"]（AKG do_bench，base/gen 同计时器，内部公平）。
"""
import asyncio
import json
import sys
import time
import os
import argparse
from pathlib import Path

ROOT = Path("/home/wangyichen/accelopt-triton")
sys.path.insert(0, "/home/wangyichen/akg/akg_agents/python")

from akg_agents.op.config.config_validator import load_config
from akg_agents.core.async_pool.task_pool import TaskPool
from akg_agents.op.langgraph_op.task import LangGraphTask
from akg_agents.core.worker.manager import register_local_worker

# 对拍 12 题（8 能生成 + 4 难题追平）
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

PROBLEM_DIR = Path("/home/wangyichen/accelopt-triton/problems/kb_level2")
OUTPUT_DIR = Path("/home/wangyichen/accelopt-triton/output/compare")
TIMEOUT_PER_PROBLEM = 1200  # 20 min


def bridge_model_config():
    """从 config.yaml model_frontend 桥接 AKG 环境变量（AKG 优先读 AIKG_*/AKG_AGENTS_*，
    fallback .akg/settings.json）。不桥接的话 AKG 会用 settings.json 的 deepseek（余额耗尽），
    与 v5 用的 GLM-5.2 不一致，对拍不公平。复用 generator.py:1326-1337 的桥接逻辑。"""
    import yaml
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    mf = cfg.get("model_frontend") or cfg.get("model") or {}
    for k in ("AIKG_BASE_URL", "AIKG_API_KEY", "AIKG_MODEL_NAME",
              "AKG_AGENTS_BASE_URL", "AKG_AGENTS_API_KEY", "AKG_AGENTS_MODEL_NAME"):
        os.environ.pop(k, None)
    os.environ["AIKG_BASE_URL"] = mf.get("url", "")
    os.environ["AIKG_API_KEY"] = mf.get("api_key", "")
    os.environ["AIKG_MODEL_NAME"] = mf.get("model", "")
    os.environ["AKG_AGENTS_BASE_URL"] = mf.get("url", "")
    os.environ["AKG_AGENTS_API_KEY"] = mf.get("api_key", "")
    os.environ["AKG_AGENTS_MODEL_NAME"] = mf.get("model", "")
    # AKG run_profile 用 subprocess 调 `python` 跑 profile 脚本；conda 环境下 subprocess 的 PATH
    # 可能不含 forge bin，导致 `[Errno 2] No such file or directory: 'python'`。把 forge bin 加到 PATH。
    forge_bin = str(Path(sys.executable).parent)
    os.environ["PATH"] = forge_bin + os.pathsep + os.environ.get("PATH", "")
    print(f"  [bridge] AKG model → {mf.get('model')} @ {mf.get('url')}", flush=True)


def extract_akg_task_desc(reference: str) -> str:
    """截取 L2 reference 的 AKG 兼容段（Model class + get_inputs/get_init_inputs），
    去掉 accelopt 专用的 expanded reference / .pt 权重段。"""
    markers = [
        "\n# --- EXPANDED REFERENCE ---",
        "\n# Frozen weights",
        "\nimport torch as _torch",
    ]
    for marker in markers:
        idx = reference.find(marker)
        if idx > 0:
            reference = reference[:idx]
    return reference.strip()


async def run_akg_single(name: str, task_desc: str, log_dir: str) -> dict:
    """跑 AKG 生成 + profile。返回 coder_code / verifier_result / profile_res。"""
    op_name = f"akg_{name}"
    await register_local_worker([0], backend="cuda", arch="a100")

    config = load_config("triton_cuda", backend="cuda")
    config["log_dir"] = log_dir  # KernelVerifier 要求 config 含 log_dir
    config["profile_settings"] = {"warmup_times": 5, "run_times": 50}

    task = LangGraphTask(
        op_name=op_name,
        task_desc=task_desc,
        task_id="0",
        dsl="triton_cuda",
        backend="cuda",
        arch="a100",
        config=config,
        framework="torch",
        workflow="coder_only_workflow",
        task_type="profile",  # 触发 verifier 节点跑 run_profile → final_state["profile_res"]
    )

    task_pool = TaskPool()
    task_pool.create_task(task.run)
    start = time.time()
    results = await task_pool.wait_all()
    elapsed = time.time() - start

    # results: [(op_name, success:bool, final_state:dict)]
    for _, success, final_state in results:
        fs = final_state or {}
        pr = fs.get("profile_res") or {}
        return {
            "name": name,
            "akg_passed": bool(success),
            "coder_code": fs.get("coder_code", ""),
            "akg_latency_us": pr.get("gen_time"),      # 微秒
            "akg_baseline_us": pr.get("base_time"),    # 微秒
            "akg_speedup": pr.get("speedup"),          # 比值 base/gen
            "elapsed_s": round(elapsed, 1),
        }
    return {
        "name": name, "akg_passed": False, "coder_code": "",
        "akg_speedup": None, "elapsed_s": round(elapsed, 1),
    }


async def run_one(name: str, output_root: Path) -> dict:
    out_dir = output_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    akg_json = out_dir / "akg.json"
    if akg_json.exists():
        print(f"  [skip] {name} (akg.json exists)")
        return json.load(open(akg_json))

    json_path = PROBLEM_DIR / f"{name}.json"
    with open(json_path) as f:
        problem = json.load(f)
    task_desc = extract_akg_task_desc(problem["reference"])
    print(f"  [akg] {name}: task_desc={len(task_desc)} chars", flush=True)

    try:
        result = await asyncio.wait_for(
            run_akg_single(name, task_desc, str(out_dir)),
            timeout=TIMEOUT_PER_PROBLEM,
        )
    except asyncio.TimeoutError:
        result = {"name": name, "akg_passed": False, "akg_speedup": None,
                  "elapsed_s": TIMEOUT_PER_PROBLEM, "error": "timeout"}
        print(f"  [timeout] {name}")
    except Exception as e:
        result = {"name": name, "akg_passed": False, "akg_speedup": None,
                  "elapsed_s": 0, "error": str(e)[:200]}
        print(f"  [err] {name}: {e}")

    result["name"] = name
    with open(akg_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    status = "PASS" if result.get("akg_passed") else "FAIL"
    print(f"  [{status}] {name}: speedup={result.get('akg_speedup')} "
          f"({result.get('elapsed_s', 0):.0f}s)", flush=True)
    return result


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", type=str, default=None, help="单题名；不指定则跑全量 PROBLEMS")
    parser.add_argument("--output", type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    names = [args.problem] if args.problem else PROBLEMS
    bridge_model_config()

    results = []
    for i, name in enumerate(names):
        print(f"\n=== [AKG {i+1}/{len(names)}] {name} ===", flush=True)
        results.append(await run_one(name, output_root))

    passed = sum(1 for r in results if r.get("akg_passed"))
    print(f"\n=== AKG DONE: {passed}/{len(results)} passed ===")
    for r in results:
        icon = "✓" if r.get("akg_passed") else "✗"
        print(f"  {icon} {r['name']}: speedup={r.get('akg_speedup')} err={r.get('error', 'none')}")


if __name__ == "__main__":
    asyncio.run(main())
