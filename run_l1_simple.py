"""Sequential runner for Level 1 beam search — DS4Pro.
- Problem 01 uses hand-written Triton matmul seed (skip Generator).
- Problems 04/23/36/40 use PyTorch reference → Generator auto-creates Triton kernel.
"""
import sys, os, json, asyncio, yaml, time, signal
from pathlib import Path
from datetime import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, "/home/wangyichen/accelopt-triton")
from main import run_search_episode
from triton_backend import load_problem, profile as triton_profile

OUTPUT_ROOT = "output/l1_batch_20260618"

# Hand-written Triton matmul kernel (only works for square/standard matmul)
TRITON_MATMUL_SEED = '''
import torch
import triton
import triton.language as tl

@triton.jit
def run_kernel(A_ptr, B_ptr, C_ptr, M, N, K,
               stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
        b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

def run(A, B):
    M, K = A.shape
    _, N = B.shape
    C = torch.empty(M, N, dtype=A.dtype, device=A.device)
    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_M']), triton.cdiv(N, meta['BLOCK_N']))
    run_kernel[grid](A, B, C, M, N, K,
                     A.stride(0), A.stride(1),
                     B.stride(0), B.stride(1),
                     C.stride(0), C.stride(1),
                     BLOCK_M=128, BLOCK_N=128, BLOCK_K=32)
    return C
'''

# Problem definitions: (label, problem_json, initial_py, seed_code_or_None_for_generator)
PROBLEMS = [
    # 01: hand-written Triton seed (fast, skip Generator)
    ("01_square_matmul", "problems/kb_level1/01_square_matrix_multiplication.json", "problems/kb_level1/01_square_matrix_multiplication_initial.py", TRITON_MATMUL_SEED),
    # 04: need Generator (matvec — seed doesn't match)
    ("04_matvec",        "problems/kb_level1/04_matrix_vector_multiplication.json", "problems/kb_level1/04_matrix_vector_multiplication_initial.py", None),
    # 23: softmax — Generator
    ("23_softmax",       "problems/kb_level1/23_softmax.json",                      "problems/kb_level1/23_softmax_initial.py", None),
    # 36: rmsnorm — Generator
    ("36_rmsnorm",       "problems/kb_level1/36_rmsnorm.json",                      "problems/kb_level1/36_rmsnorm_initial.py", None),
    # 40: layernorm — Generator
    ("40_layernorm",     "problems/kb_level1/40_layernorm.json",                    "problems/kb_level1/40_layernorm_initial.py", None),
]


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("Operation timed out")


async def run_one(label, prob_path, init_path, seed_code, config, timeout_min=25):
    """Run one problem through beam search."""
    problem = load_problem(prob_path)

    output_dir = os.path.join(OUTPUT_ROOT, label)
    os.makedirs(output_dir, exist_ok=True)

    t0 = time.time()

    if seed_code:
        # Use pre-written Triton seed
        print(f"[{label}] Profiling seed kernel...")
        profile_result = triton_profile(seed_code, problem, timeout_seconds=60)
        if not profile_result.latency_ms:
            print(f"[{label}] ❌ Seed kernel profiling failed: {str(profile_result.error)[:200]}")
            return {"label": label, "status": "seed_profile_fail", "error": str(profile_result.error)[:200]}
        baseline_ms = profile_result.latency_ms
        initial = {"code": seed_code, "solution_path": init_path, "latency_ms": baseline_ms}
        print(f"[{label}] Seed kernel latency: {baseline_ms:.4f} ms")
    else:
        # Use PyTorch reference — Generator will auto-create Triton kernel
        print(f"[{label}] Using PyTorch reference — Generator will create Triton kernel...")
        with open(init_path) as f:
            pytorch_code = f.read()
        initial = {"code": pytorch_code, "solution_path": init_path, "latency_ms": None}
        baseline_ms = None

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(timeout_min * 60)

    try:
        import torch; torch.cuda.empty_cache()

        result = await run_search_episode(
            initial, problem, config,
            episode_id=0,
            episode_output_dir=output_dir,
        )

        signal.alarm(0)
        elapsed = time.time() - t0
        best_lat = result["best_latency_ms"]

        if baseline_ms is None:
            # Baseline was set by Generator inside run_search_episode
            # Get it from the first iteration's best candidate latency
            baseline_ms = best_lat  # Approximate — actual baseline not captured here

        speedup = baseline_ms / best_lat if (baseline_ms and best_lat) else None

        status = "improved" if (speedup and speedup > 1.01) else \
                 "no_change" if (speedup and speedup >= 0.99) else \
                 "regression" if best_lat else "all_failed"

        r = {
            "label": label, "status": status,
            "baseline_ms": baseline_ms, "best_ms": best_lat,
            "speedup": round(speedup, 4) if speedup else None,
            "iters": len(result["results"]),
            "num_candidates": len(result["candidates"]),
            "elapsed_s": round(elapsed),
            "config": {"rounds": config["iters"], "breadth": config["breadth"], "num_samples": config["num_samples"]},
        }

        # Save candidates
        for i, cand in enumerate(result["candidates"]):
            with open(os.path.join(output_dir, f"candidate_{i}.py"), "w") as f:
                f.write(cand.get("code", "# empty"))

        with open(os.path.join(output_dir, "result.json"), "w") as f:
            json.dump(r, f, indent=2, default=str)

        print(f"[{label}] ✅ {status} | baseline={baseline_ms:.4f} best={best_lat:.4f} speedup={r['speedup']}x | {elapsed:.0f}s")

    except TimeoutError:
        signal.alarm(0)
        elapsed = time.time() - t0
        print(f"[{label}] ⏰ TIMEOUT after {elapsed:.0f}s")
        return {"label": label, "status": "timeout", "elapsed_s": round(elapsed)}
    except Exception as e:
        signal.alarm(0)
        elapsed = time.time() - t0
        print(f"[{label}] ❌ ERROR: {e}")
        import traceback; traceback.print_exc()
        return {"label": label, "status": "error", "error": str(e)[:300], "elapsed_s": round(elapsed)}

    return r


async def main():
    with open("config.yaml") as f:
        base_config = yaml.safe_load(f)

    config = dict(base_config)
    config.update({
        "iters": 3, "breadth": 2, "num_samples": 1,
        "topk_candidates": 2, "timeout_seconds": 120,
    })

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    meta = {
        "timestamp": datetime.now().isoformat(),
        "approach": "hand_written_seed_01_generator_04_23_36_40",
        "params": {"rounds": config["iters"], "breadth": config["breadth"], "num_samples": config["num_samples"]},
        "model": config.get("model", {}),
    }
    with open(os.path.join(OUTPUT_ROOT, "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    all_results = []
    for label, prob, init, seed in PROBLEMS:
        print(f"\n{'='*60}")
        print(f"[{label}] Starting...")
        print(f"{'='*60}")
        r = await run_one(label, prob, init, seed, config, timeout_min=30)
        if r:
            all_results.append(r)

    # Summary
    print(f"\n{'='*75}")
    print("SUMMARY — accelopt-triton beam search (DS4Pro, 3 rounds, breadth=2)")
    print(f"{'='*75}")
    print(f"{'Label':<22} {'Status':<15} {'Baseline':>10} {'Best':>10} {'Speedup':>8} {'Time':>7}")
    print("-" * 75)
    for r in all_results:
        print(f"{r['label']:<22} {r['status']:<15} "
              f"{r.get('baseline_ms', 0) or 0:>10.4f} {r.get('best_ms', 0) or 0:>10.4f} "
              f"{r.get('speedup', 0) or 1.0:>8.2f}x {r.get('elapsed_s', 0):>6}s")

    with open(os.path.join(OUTPUT_ROOT, "_results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    improved = sum(1 for r in all_results if r.get("status") == "improved")
    print(f"\nImproved: {improved}/{len(all_results)}")
    print(f"Saved to {os.path.abspath(OUTPUT_ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
