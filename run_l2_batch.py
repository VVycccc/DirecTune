"""Sequential runner for 5 Level 2 problems through full accelopt-triton pipeline.
Each problem: Fuser → Generator → Compose → Beam Search (3 rounds).
Uses subprocess isolation for CUDA safety.
"""
import subprocess, sys, os, json, time
from pathlib import Path
from datetime import datetime

OUTPUT_ROOT = "/home/wangyichen/accelopt-triton/output/l2_batch_20260618"
PYTHON = "/home/wangyichen/miniconda3/envs/forge/bin/python"
MAIN = "/home/wangyichen/accelopt-triton/main.py"
CONFIG = "/home/wangyichen/accelopt-triton/config.yaml"
PROBLEM_DIR = "/home/wangyichen/accelopt-triton/problems/kb_level2"

# 5 matmul/gemm fusion problems (all have weights)
PROBLEMS = [
    "29_Matmul_Mish_Mish",          # known to pass in previous AKG comparison
    "14_Gemm_Divide_Sum_Scaling",
    "22_Matmul_Scale_ResidualAdd_Clamp_LogSumExp_Mish",
    "40_Matmul_Scaling_ResidualAdd",
    "33_Gemm_Scale_BatchNorm",
]

ROUNDS = 3
BREADTH = 2
NUM_SAMPLES = 1
TIMEOUT_PER = 2400  # 40 min per problem (L2 takes longer: Fuser+Generator+Search)


def run_one(name):
    prob_path = os.path.join(PROBLEM_DIR, f"{name}.json")
    init_path = os.path.join(PROBLEM_DIR, f"{name}_initial.py")
    out_dir = os.path.join(OUTPUT_ROOT, name)
    os.makedirs(out_dir, exist_ok=True)

    # Also log stdout/stderr to file
    log_path = os.path.join(out_dir, "run.log")

    cmd = [
        PYTHON, MAIN,
        "--config", CONFIG,
        "--problem", prob_path,
        "--initial", init_path,
        "--rounds", str(ROUNDS),
        "--breadth", str(BREADTH),
        "--num-samples", str(NUM_SAMPLES),
        "--output", out_dir,
    ]

    print(f"[{name}] Starting...")
    t0 = time.time()

    with open(log_path, "w") as log:
        log.write(f"CMD: {' '.join(cmd)}\n\n")

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1"},
            )

            output_lines = []
            for line in proc.stdout:
                line = line.rstrip()
                output_lines.append(line)
                log.write(line + "\n")
                log.flush()
                # Print key lines for monitoring
                if any(kw in line for kw in ["Planner:", "Executor:", "Best latency", "Summarizer:", "Checkpoint", "Problem:", "Fuser", "Generator", "Error", "FAIL"]):
                    print(f"  [{name}] {line[:200]}")

            proc.wait(timeout=TIMEOUT_PER)
            elapsed = time.time() - t0

            if proc.returncode != 0:
                status = "crash"
                print(f"[{name}] ❌ CRASH (rc={proc.returncode}) after {elapsed:.0f}s")
            else:
                status = "completed"
                print(f"[{name}] ✅ Completed in {elapsed:.0f}s")

            # Check for results
            result = {"name": name, "status": status, "elapsed_s": round(elapsed), "returncode": proc.returncode}

            # Find best latency from checkpoints
            best_ms = None
            for ckpt in sorted(Path(out_dir).glob("checkpoint_iter*.json")):
                try:
                    d = json.load(open(ckpt))
                    for c in d.get("candidates", []):
                        lat = c.get("latency_ms")
                        if lat and (best_ms is None or lat < best_ms):
                            best_ms = lat
                except Exception:
                    pass
            result["best_ms"] = round(best_ms, 4) if best_ms else None

        except subprocess.TimeoutExpired:
            proc.kill()
            elapsed = time.time() - t0
            status = "timeout"
            print(f"[{name}] ⏰ TIMEOUT after {elapsed:.0f}s")
            result = {"name": name, "status": "timeout", "elapsed_s": round(elapsed)}
        except Exception as e:
            elapsed = time.time() - t0
            print(f"[{name}] ❌ ERROR: {e}")
            result = {"name": name, "status": "error", "error": str(e)[:200], "elapsed_s": round(elapsed)}

    return result


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    meta = {
        "timestamp": datetime.now().isoformat(),
        "problems": PROBLEMS,
        "params": {"rounds": ROUNDS, "breadth": BREADTH, "num_samples": NUM_SAMPLES},
    }
    with open(os.path.join(OUTPUT_ROOT, "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    all_results = []
    for name in PROBLEMS:
        print(f"\n{'='*60}")
        r = run_one(name)
        if r:
            all_results.append(r)

    with open(os.path.join(OUTPUT_ROOT, "_results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print("L2 BATCH SUMMARY")
    print(f"{'='*70}")
    print(f"{'Name':<50} {'Status':<12} {'Best':>8} {'Time':>6}")
    print("-" * 80)
    for r in all_results:
        best = f"{r.get('best_ms', 0) or 0:.4f}" if r.get('best_ms') else "N/A"
        print(f"{r['name']:<50} {r['status']:<12} {best:>8} {r['elapsed_s']:>5}s")

    print(f"\nSaved to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
