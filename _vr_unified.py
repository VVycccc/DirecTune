"""Verify unified --rounds loop on Level 1, 2, 3.

Runs with subprocess isolation (one CUDA crash won't poison the next).
"""
import sys, os, json, yaml, time, subprocess

PROBLEMS = [
    ("L1_matmul",    "problems/kb_level1/01_square_matrix_multiplication.json",   "problems/kb_level1/01_square_matrix_multiplication_initial.py"),
    ("L2_gemm_leaky","problems/kb_level2/12_Gemm_Multiply_LeakyReLU.json",       "problems/kb_level2/12_Gemm_Multiply_LeakyReLU_initial.py"),
    ("L3_mlp",       "problems/kb_level3/1_MLP.json",                             "problems/kb_level3/1_MLP_initial.py"),
]

WORKER = """
import sys, os, json, yaml, time, asyncio
sys.path.insert(0, '/home/wangyichen/accelopt-triton')
from triton_backend import load_problem, profile as triton_profile
from optimize_loop import run_episodic_loop

async def run():
    config = json.loads(sys.argv[1])
    label = sys.argv[2]
    problem = load_problem(config["problem"])
    code = open(config["initial_solution"]).read()
    is_level2 = "nn.Module" in code

    # Fuser for Level 2+
    if is_level2:
        try:
            from fuser import extract_subgraphs
            from generator import generate_kernel as gen_kernel
            subgraphs = await extract_subgraphs(code, config)
            if subgraphs:
                sub_kernels = []
                for sg in subgraphs[:2]:
                    ref = sg.get("reference_code", "")
                    if not ref: continue
                    r = await gen_kernel(problem, ref, f"Implement {sg['type']}", config)
                    if r: sub_kernels.append({"id": sg["id"], "code": r["code"]})
                if sub_kernels:
                    code = "\\n\\n".join(k["code"] for k in sub_kernels)
        except Exception as e:
            pass  # Continue with raw code

    baseline = triton_profile(code, problem, timeout_seconds=120)
    if not baseline.latency_ms:
        print(f"RESULT: {{\\"label\\": \\"{label}\\", \\"status\\": \\"baseline_fail\\", \\"error\\": \\"{baseline.error[:200]}\\"}}")
        return
    import torch; torch.cuda.empty_cache()

    ic = {"code": code, "solution_path": config["initial_solution"], "latency_ms": baseline.latency_ms}
    t0 = time.time()
    result = await run_episodic_loop(ic, problem, config,
        rounds=config.get("rounds", 4), episode_span=config.get("episode_span", 2),
        baseline_latency_ms=baseline.latency_ms)
    elapsed = time.time() - t0
    c = result["champion"]
    speedup = baseline.latency_ms / c["latency_ms"] if c.get("latency_ms") else None
    out_root = config["output_dir"]
    artifacts = []
    for f in ["lessons.json", "LESSONS.md", "champion.json", "episodic_report.json"]:
        if os.path.exists(f"{out_root}/{f}"): artifacts.append(f)
    r = {
        "label": label, "status": "ok",
        "baseline_ms": baseline.latency_ms, "champion_ms": c.get("latency_ms"),
        "speedup": round(speedup, 4) if speedup else None,
        "episodes": len(result["episodes"]), "lessons": len(result["lessons"]),
        "elapsed_s": round(elapsed), "artifacts": artifacts,
    }
    # Strategy lib check
    strat_root = config.get("strategy_root", f"{out_root}/_strategies")
    if os.path.exists(f"{strat_root}/by_op_type"):
        r["has_strategy_lib"] = True
    print(f"RESULT: {json.dumps(r)}")
asyncio.run(run())
"""

with open("config.yaml") as f:
    base = yaml.safe_load(f)

for label, prob, init in PROBLEMS:
    print(f"\n{'='*60}")
    print(f"[{label}] Starting...")
    config = dict(base)
    config.update({
        "problem": prob, "initial_solution": init,
        "output_dir": f"output/_vr_{label}",
        "rounds": 4, "episode_span": 2,
        "breadth": 1, "num_samples": 1, "topk_candidates": 1,
    })
    os.makedirs(config["output_dir"], exist_ok=True)

    t0 = time.time()
    proc = subprocess.run(
        ["python", "-u", "-c", WORKER, json.dumps(config), label],
        capture_output=True, text=True, timeout=1200,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    elapsed = time.time() - t0

    for line in proc.stdout.splitlines():
        if line.startswith("RESULT:"):
            r = json.loads(line.split("RESULT:", 1)[1])
            print(f"[{label}] status={r['status']}  baseline={r.get('baseline_ms',0):.4f}ms  "
                  f"champion={r.get('champion_ms',0):.4f}ms  speedup={r.get('speedup',1):.2f}x  "
                  f"episodes={r.get('episodes',0)}  lessons={r.get('lessons',0)}  "
                  f"artifacts={r.get('artifacts',[])}  ({r.get('elapsed_s',0)}s)")
            if r.get("has_strategy_lib"):
                print(f"[{label}]   global strategy library ✓")
        else:
            # Only show summary lines
            if any(kw in line for kw in ["Episode", "Loop complete", "rounds", "Champion:", "Lessons:", "baseline"]):
                print(f"[{label}] {line[:150]}")
    if proc.returncode != 0:
        print(f"[{label}] ❌ exit={proc.returncode} stderr={proc.stderr[-300:]}")
    else:
        print(f"[{label}] ✓ completed ({elapsed:.0f}s)")
