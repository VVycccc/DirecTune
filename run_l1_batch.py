"""Batch run 5 Level 1 problems through accelopt-triton beam search.

Each problem runs in its own subprocess for CUDA isolation.
Results saved to output/l1_batch_20260618/
"""

import sys, os, json, asyncio, yaml, time, subprocess
from pathlib import Path
from datetime import datetime

# ── 5 diverse Level 1 problems (non-conv, likely to pass Generator) ──
PROBLEMS = [
    ("01_square_matmul",      "problems/kb_level1/01_square_matrix_multiplication.json",      "problems/kb_level1/01_square_matrix_multiplication_initial.py"),
    ("04_matvec",             "problems/kb_level1/04_matrix_vector_multiplication.json",      "problems/kb_level1/04_matrix_vector_multiplication_initial.py"),
    ("23_softmax",            "problems/kb_level1/23_softmax.json",                           "problems/kb_level1/23_softmax_initial.py"),
    ("36_rmsnorm",            "problems/kb_level1/36_rmsnorm.json",                           "problems/kb_level1/36_rmsnorm_initial.py"),
    ("40_layernorm",          "problems/kb_level1/40_layernorm.json",                         "problems/kb_level1/40_layernorm_initial.py"),
]

# Beam search params
ROUNDS = 3
BREADTH = 2
NUM_SAMPLES = 1

# Output root
OUTPUT_ROOT = "output/l1_batch_20260618"

# ── Worker script (runs inside subprocess) ──
WORKER_SCRIPT = r'''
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

    # Baseline profile
    baseline = triton_profile(code, problem, timeout_seconds=120)
    if not baseline.latency_ms:
        r = {
            "label": label, "status": "baseline_fail",
            "error": baseline.error[:300] if baseline.error else "unknown",
        }
    else:
        import torch; torch.cuda.empty_cache()

        initial_candidate = {
            "code": code,
            "solution_path": config["initial_solution"],
            "latency_ms": baseline.latency_ms,
        }

        # Run beam search (auto-calls Generator if initial is not Triton)
        result = await run_search_episode(
            initial_candidate, problem, config,
            episode_id=0,
            episode_output_dir=config["output_dir"],
        )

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
            "label": label,
            "status": status,
            "baseline_ms": baseline.latency_ms,
            "best_ms": best_lat,
            "speedup": round(speedup, 4) if speedup else None,
            "iters": len(result["results"]),
            "num_candidates": len(result["candidates"]),
            "elapsed_s": round(elapsed),
            "config": {
                "rounds": config["iters"],
                "breadth": config["breadth"],
                "num_samples": config["num_samples"],
                "topk_candidates": config.get("topk_candidates", 2),
            },
        }

        # Collect per-iteration details
        r["iterations"] = result["results"]

        # Save final candidates
        for i, cand in enumerate(result["candidates"]):
            cand_file = f"candidate_{i}.py"
            cand_path = os.path.join(config["output_dir"], cand_file)
            with open(cand_path, "w") as f:
                f.write(cand.get("code", "# empty"))
            r.setdefault("candidate_files", []).append(cand_file)

    # Save result JSON
    result_path = os.path.join(config["output_dir"], "result.json")
    with open(result_path, "w") as f:
        json.dump(r, f, indent=2, default=str)

    print("RESULT_JSON:", json.dumps(r, default=str))
    return r

asyncio.run(run())
'''


def run_one(label, problem_path, initial_path, base_config):
    """Run a single problem in subprocess isolation."""
    config = dict(base_config)
    output_dir = os.path.join(OUTPUT_ROOT, label)
    os.makedirs(output_dir, exist_ok=True)

    config.update({
        "problem": problem_path,
        "initial_solution": initial_path,
        "output_dir": output_dir,
        "iters": ROUNDS,
        "breadth": BREADTH,
        "num_samples": NUM_SAMPLES,
        "topk_candidates": 2,
    })

    config_json = json.dumps(config)

    t0 = time.time()
    proc = subprocess.run(
        ["python", "-u", "-c", WORKER_SCRIPT, config_json, label],
        capture_output=True, text=True, timeout=1800,  # 30 min per problem
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    elapsed = time.time() - t0

    result = None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            try:
                result = json.loads(line.split("RESULT_JSON:", 1)[1])
            except json.JSONDecodeError:
                result = {"label": label, "status": "parse_error", "error": line[:200]}
        else:
            print(f"[{label}] {line}")

    # Show relevant stderr
    if proc.stderr:
        for line in proc.stderr.splitlines()[-10:]:
            print(f"[{label}:stderr] {line[:200]}")

    if proc.returncode != 0:
        result = result or {"label": label}
        result["status"] = "crash"
        result["returncode"] = proc.returncode
        result["stderr_tail"] = proc.stderr[-500:] if proc.stderr else ""

    if result:
        result["wall_elapsed_s"] = round(elapsed)

    return result


def print_summary(all_results):
    """Print formatted summary table."""
    print(f"\n{'='*90}")
    print(f"BATCH SUMMARY — {len(all_results)} Level 1 problems")
    print(f"{'='*90}")
    header = f"{'Label':<22} {'Status':<15} {'Baseline':>10} {'Best':>10} {'Speedup':>8} {'Iters':>6} {'Time':>7}"
    print(header)
    print("-" * 90)

    improved = no_change = failed = crashed = 0
    total_speedup = 0.0
    n_improved = 0

    for r in all_results:
        label = r.get('label', '?')
        status = r.get('status', '?')
        bl = r.get('baseline_ms')
        best = r.get('best_ms')
        su = r.get('speedup')
        iters = r.get('iters', 0)
        elapsed = r.get('wall_elapsed_s', r.get('elapsed_s', 0))

        bl_str = f"{bl:>10.4f}" if bl else "     N/A"
        best_str = f"{best:>10.4f}" if best else "     N/A"
        su_str = f"{su:>8.2f}x" if su else "    N/A"

        print(f"{label:<22} {status:<15} {bl_str} {best_str} {su_str} {iters:>6} {elapsed:>6}s")

        if status == "improved":
            improved += 1
            if su:
                total_speedup += su
                n_improved += 1
        elif status in ("no_change",):
            no_change += 1
        elif status in ("regression", "all_failed", "baseline_fail"):
            failed += 1
        else:
            crashed += 1

    print("-" * 90)
    print(f"Improved: {improved}  No change: {no_change}  Failed: {failed}  Crashed: {crashed}")
    if n_improved > 0:
        print(f"Mean speedup (improved): {total_speedup / n_improved:.2f}x")
    print(f"\nResults saved to: {os.path.abspath(OUTPUT_ROOT)}")


def main():
    # Load base config
    with open("config.yaml") as f:
        base_config = yaml.safe_load(f)

    # Create output root
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    # Metadata
    meta = {
        "timestamp": datetime.now().isoformat(),
        "problems": [p[0] for p in PROBLEMS],
        "params": {
            "rounds": ROUNDS,
            "breadth": BREADTH,
            "num_samples": NUM_SAMPLES,
            "topk_candidates": 2,
        },
        "model": base_config.get("model", {}),
    }
    with open(os.path.join(OUTPUT_ROOT, "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    all_results = []
    for label, prob, init in PROBLEMS:
        print(f"\n{'='*60}")
        print(f"[{label}] Starting...  ({prob})")
        print(f"{'='*60}")
        try:
            r = run_one(label, prob, init, base_config)
            if r:
                all_results.append(r)
        except subprocess.TimeoutExpired:
            print(f"[{label}] TIMEOUT (1800s)")
            all_results.append({"label": label, "status": "timeout"})
        except Exception as e:
            print(f"[{label}] LAUNCHER ERROR: {e}")
            all_results.append({"label": label, "status": "launcher_error", "error": str(e)})

    # Save aggregate results
    agg_path = os.path.join(OUTPUT_ROOT, "_results.json")
    with open(agg_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print_summary(all_results)


if __name__ == "__main__":
    main()
