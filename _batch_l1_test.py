"""Batch test with subprocess isolation: 10 Level 1 problems.

Each problem runs in its own subprocess so a CUDA crash in one
doesn't corrupt the context for the next.
"""
import sys, os, json, asyncio, yaml, time, subprocess, tempfile
from pathlib import Path

PROBLEMS = [
    ("01_square",       "problems/kb_level1/01_square_matrix_multiplication.json",       "problems/kb_level1/01_square_matrix_multiplication_initial.py"),
    ("02_standard",     "problems/kb_level1/02_standard_matrix_multiplication.json",     "problems/kb_level1/02_standard_matrix_multiplication_initial.py"),
    ("07_small_k",      "problems/kb_level1/07_matmul_with_small_k_dimension.json",     "problems/kb_level1/07_matmul_with_small_k_dimension_initial.py"),
    ("08_irregular",    "problems/kb_level1/08_matmul_with_irregular_shapes.json",       "problems/kb_level1/08_matmul_with_irregular_shapes_initial.py"),
    ("09_tall_skinny",  "problems/kb_level1/09_tall_skinny_matrix_multiplication.json", "problems/kb_level1/09_tall_skinny_matrix_multiplication_initial.py"),
    ("10_3d",           "problems/kb_level1/10_3d_tensor_matrix_multiplication.json",   "problems/kb_level1/10_3d_tensor_matrix_multiplication_initial.py"),
    ("12_diagonal",     "problems/kb_level1/12_matmul_with_diagonal_matrices.json",     "problems/kb_level1/12_matmul_with_diagonal_matrices_initial.py"),
    ("13_symmetric",    "problems/kb_level1/13_matmul_for_symmetric_matrices.json",     "problems/kb_level1/13_matmul_for_symmetric_matrices_initial.py"),
    ("16_transposed_a", "problems/kb_level1/16_matmul_with_transposed_a.json",          "problems/kb_level1/16_matmul_with_transposed_a_initial.py"),
    ("17_transposed_b", "problems/kb_level1/17_matmul_with_transposed_b.json",          "problems/kb_level1/17_matmul_with_transposed_b_initial.py"),
]

WORKER_SCRIPT = """
import sys, os, json, asyncio, yaml, time
sys.path.insert(0, '/home/wangyichen/accelopt-triton')
from main import run_search_episode
from triton_backend import load_problem, profile as triton_profile

async def run():
    config = json.loads(sys.argv[1])
    label = sys.argv[2]

    problem = load_problem(config["problem"])
    code = open(config["initial_solution"]).read()

    t0 = time.time()
    baseline = triton_profile(code, problem, timeout_seconds=120)
    if not baseline.latency_ms:
        r = {"label": label, "status": "baseline_fail", "error": baseline.error[:300]}
    else:
        import torch; torch.cuda.empty_cache()
        ic = {"code": code, "solution_path": config["initial_solution"], "latency_ms": baseline.latency_ms}
        result = await run_search_episode(ic, problem, config, episode_id=0)
        elapsed = time.time() - t0
        best_lat = result["best_latency_ms"]
        speedup = baseline.latency_ms / best_lat if best_lat else None
        if speedup and speedup > 1.01:
            status = "improved"
        elif speedup and speedup >= 0.99:
            status = "no_change"
        elif best_lat:
            status = "regression"
        else:
            status = "all_failed"
        r = {
            "label": label, "status": status,
            "baseline_ms": baseline.latency_ms, "best_ms": best_lat,
            "speedup": round(speedup, 4) if speedup else None,
            "iters": len(result["results"]), "candidates": len(result["candidates"]),
            "elapsed_s": round(elapsed),
        }

        # Check checkpoints
        ckpts = list(Path(config["output_dir"]).glob("checkpoint_iter*.json"))
        r["checkpoints"] = len(ckpts)

    print("RESULT_JSON:", json.dumps(r))
    return r

asyncio.run(run())
"""

def run_one(label, problem_path, initial_path, base_config):
    config = dict(base_config)
    config.update({
        "problem": problem_path,
        "initial_solution": initial_path,
        "output_dir": f"output/_batch_l1/{label}",
        "iters": 3, "breadth": 1, "num_samples": 1, "topk_candidates": 1,
    })
    os.makedirs(config["output_dir"], exist_ok=True)

    config_json = json.dumps(config)

    t0 = time.time()
    proc = subprocess.run(
        ["python", "-u", "-c", WORKER_SCRIPT, config_json, label],
        capture_output=True, text=True, timeout=900,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    elapsed = time.time() - t0

    stdout = proc.stdout
    stderr = proc.stderr

    # Print worker output (without the RESULT_JSON line)
    for line in stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            try:
                result = json.loads(line.split("RESULT_JSON:", 1)[1])
            except json.JSONDecodeError:
                result = {"label": label, "status": "parse_error", "error": line[:200]}
        else:
            print(f"[{label}] {line}")

    if stderr:
        # Only show relevant stderr (skip tracebacks from crashed kernels)
        for line in stderr.splitlines()[:5]:
            if "Error" in line or "error" in line or "Traceback" in line:
                print(f"[{label}] STDERR: {line[:200]}")

    if proc.returncode != 0:
        result = {"label": label, "status": "crash", "returncode": proc.returncode,
                  "stderr_tail": stderr[-500:] if stderr else ""}

    result["elapsed_s"] = round(elapsed)
    return result


def main():
    with open("config.yaml") as f:
        base_config = yaml.safe_load(f)

    results = []
    for label, prob, init in PROBLEMS:
        print(f"\n{'='*60}")
        print(f"[{label}] Starting (subprocess)...")
        print(f"{'='*60}")
        try:
            r = run_one(label, prob, init, base_config)
            results.append(r)
        except subprocess.TimeoutExpired:
            print(f"[{label}] ❌ TIMEOUT (900s)")
            results.append({"label": label, "status": "timeout"})
        except Exception as e:
            print(f"[{label}] ❌ LAUNCHER EXCEPTION: {e}")
            results.append({"label": label, "status": "launcher_error", "error": str(e)})

    # Summary
    print(f"\n{'='*70}")
    print(f"BATCH SUMMARY: {len(results)} problems (subprocess-isolated)")
    print(f"{'='*70}")
    print(f"{'Label':<20} {'Status':<15} {'Baseline':>10} {'Best':>10} {'Speedup':>8} {'Iters':>6} {'Cands':>7} {'Ckpts':>6} {'Time':>6}")
    print("-" * 95)
    improved = no_change = failed = exceptions = 0
    total_speedup = 0.0
    n_improved = 0
    for r in results:
        print(f"{r['label']:<20} {r['status']:<15} "
              f"{r.get('baseline_ms', 0) or 0:>10.4f} {r.get('best_ms', 0) or 0:>10.4f} "
              f"{r.get('speedup', 0) or 1.0:>8.2f}x {r.get('iters', 0):>6} "
              f"{r.get('candidates', 0):>7} {r.get('checkpoints', 0):>6} {r.get('elapsed_s', 0):>5}s")
        s = r["status"]
        if s == "improved":
            improved += 1
            total_speedup += r.get("speedup", 1.0)
            n_improved += 1
        elif s in ("no_change",):
            no_change += 1
        elif s in ("regression", "all_failed", "baseline_fail"):
            failed += 1
        else:
            exceptions += 1

    print("-" * 95)
    print(f"Improved: {improved}  No change: {no_change}  Failed: {failed}  Exceptions: {exceptions}")
    if n_improved > 0:
        print(f"Avg speedup (improved): {total_speedup/n_improved:.2f}x")


if __name__ == "__main__":
    main()
