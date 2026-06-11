"""Direct test of v3 generator on conv problems — bypasses main.py baseline profiling."""
import asyncio
import json
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from generator import generate_kernel
from triton_backend import Problem


async def test_conv(problem_path: str, initial_path: str, label: str):
    # Load problem
    with open(problem_path) as f:
        prob_data = json.load(f)
    with open(initial_path) as f:
        initial_code = f.read()

    problem = Problem(
        name=prob_data["name"],
        inputs=prob_data["inputs"],
        outputs=prob_data["outputs"],
        reference=prob_data["reference"],
    )

    # Load config
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    optimization_plan = f"Generate a Triton kernel for: {prob_data['name']}\nop_type: {prob_data.get('op_type', 'unknown')}"

    print(f"\n{'='*60}")
    print(f"Testing {label}: {prob_data['name']}")
    print(f"Inputs: {json.dumps(prob_data['inputs'])}")
    print(f"gen_mode: {config.get('gen_mode', 'v3')}")
    print(f"model_frontend: {config.get('model_frontend', {}).get('model', 'N/A')}")
    print(f"{'='*60}")

    result = await generate_kernel(
        problem=problem,
        baseline_code=initial_code,
        optimization_plan=optimization_plan,
        config=config,
    )

    print(f"\nResult: {'PASSED' if result else 'FAILED'}")
    if result:
        print(f"  Worker: {result.get('worker_id')}")
        print(f"  Refinement rounds: {result.get('refinement_rounds')}")
        print(f"  Latency: {result.get('latency_ms')}")
        print(f"  Code length: {len(result.get('code', ''))}")
    return result


async def main():
    results = {}

    # L1: standard conv2d (problem 63 — 4D weight, no dataset bug)
    r = await test_conv(
        "problems/kb_level1/63_conv_standard_2d_square_input_square_kernel.json",
        "problems/kb_level1/63_conv_standard_2d_square_input_square_kernel_initial.py",
        "L1-conv2d"
    )
    results["L1_63"] = r

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for name, r in results.items():
        print(f"  {name}: {'PASSED' if r else 'FAILED'}")


if __name__ == "__main__":
    asyncio.run(main())
