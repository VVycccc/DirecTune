"""AKG vs accelopt-triton v4 comparison test on 5 L2 problems.

Runs AKG with the SAME DeepSeek v4 Pro model for fair comparison.
"""
import asyncio
import json
import sys
import time
import os
from pathlib import Path

sys.path.insert(0, "/home/wangyichen/akg/akg_agents/python")

from akg_agents.op.config.config_validator import load_config
from akg_agents.core.async_pool.task_pool import TaskPool
from akg_agents.op.langgraph_op.task import LangGraphTask
from akg_agents.core.worker.manager import register_local_worker

PROBLEMS = [
    "28_BMM_InstanceNorm_Sum_ResidualAdd_Multiply",
    "29_Matmul_Mish_Mish",
    "30_Gemm_GroupNorm_Hardtanh",
    "37_Matmul_Swish_Sum_GroupNorm",
    "40_Matmul_Scaling_ResidualAdd",
]

PROBLEM_DIR = Path("/home/wangyichen/accelopt-triton/problems/kb_level2")
OUTPUT_DIR = Path("/home/wangyichen/accelopt-triton/output/akg_compare")
TIMEOUT_PER_PROBLEM = 1200  # 20 min per problem


def extract_akg_task_desc(reference: str) -> str:
    """Extract the AKG-compatible part from the L2 reference.

    The L2 reference has: Model class + get_inputs/get_init_inputs + batch_size vars,
    followed by an expanded reference section (accelopt-triton specific).
    We keep only the part before the expanded reference.
    """
    # Cut at the expanded reference marker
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


async def run_akg_single(name: str, task_desc: str) -> dict:
    """Run AKG on a single problem."""
    op_name = f"akg_{name}"

    # Register local worker for GPU (CUDA)
    await register_local_worker([0], backend="cuda", arch="a100")

    # Load config for triton_cuda DSL, coder_only workflow
    config = load_config("triton_cuda", backend="cuda")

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
    )

    task_pool = TaskPool()
    task_pool.create_task(task.run)
    start = time.time()
    results = await task_pool.wait_all()
    elapsed = time.time() - start

    for name_out, result, _ in results:
        return {
            "name": name,
            "passed": result,
            "elapsed_s": round(elapsed, 1),
        }


async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for i, name in enumerate(PROBLEMS):
        print(f"\n{'='*60}")
        print(f"[AKG {i+1}/{len(PROBLEMS)}] {name}")
        print(f"{'='*60}", flush=True)

        # Load problem
        json_path = PROBLEM_DIR / f"{name}.json"
        with open(json_path) as f:
            problem = json.load(f)

        reference = problem["reference"]
        task_desc = extract_akg_task_desc(reference)
        print(f"  Task desc: {len(task_desc)} chars")

        try:
            result = await asyncio.wait_for(
                run_akg_single(name, task_desc),
                timeout=TIMEOUT_PER_PROBLEM,
            )
            results.append(result)
            status = "PASSED" if result["passed"] else "FAILED"
            print(f"  {status} ({result['elapsed_s']:.0f}s)")
        except asyncio.TimeoutError:
            results.append({
                "name": name,
                "passed": False,
                "elapsed_s": TIMEOUT_PER_PROBLEM,
                "error": "timeout",
            })
            print(f"  TIMEOUT ({TIMEOUT_PER_PROBLEM}s)")
        except Exception as e:
            results.append({
                "name": name,
                "passed": False,
                "elapsed_s": 0,
                "error": str(e)[:200],
            })
            print(f"  ERROR: {e}")

        # Save after each
        results_path = OUTPUT_DIR / "akg_results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

    # Summary
    passed = sum(1 for r in results if r.get("passed"))
    print(f"\n{'='*60}")
    print(f"AKG RESULTS: {passed}/{len(results)} passed")
    print(f"{'='*60}")
    for r in results:
        icon = "✓" if r.get("passed") else "✗"
        print(f"  {icon} {r['name']}: {r.get('elapsed_s', 0):.0f}s, error={r.get('error', 'none')}")


if __name__ == "__main__":
    asyncio.run(main())
