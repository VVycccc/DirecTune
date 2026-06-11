"""Test v3 generator on L1 conv with deterministic weight creation."""
import asyncio
import json
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from generator import generate_kernel
from triton_backend import Problem

# Use a fixed-seed reference that matches nn.Conv2d initialization
CONV_REFERENCE = '''import torch
import torch.nn.functional as F

torch.manual_seed(42)
_weight = torch.randn(32, 16, 3, 3)
_bias = torch.zeros(32)

def run(x):
    return F.conv2d(x, _weight, _bias, stride=2, padding=1)
'''

async def main():
    problem = Problem(
        name="l1_conv_test",
        inputs=[{"name": "x", "shape": [8, 16, 128, 128], "dtype": "float32"}],
        outputs=[{"name": "output", "shape": [8, 32, 64, 64], "dtype": "float32"}],
        reference=CONV_REFERENCE,
    )

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    print(f"Testing L1 conv2d (deterministic weights)")
    print(f"  Input:  [8, 16, 128, 128] f32")
    print(f"  Weight: [32, 16, 3, 3], stride=2, padding=1")
    print(f"  gen_mode: {config.get('gen_mode', 'v3')}")
    print()

    result = await generate_kernel(
        problem=problem,
        baseline_code=CONV_REFERENCE,
        optimization_plan="Generate a Triton conv2d kernel with weight [32,16,3,3], stride=2, padding=1.",
        config=config,
    )

    print(f"\n{'='*60}")
    print(f"Result: {'PASSED' if result else 'FAILED'}")
    if result:
        print(f"  Refinement rounds: {result.get('refinement_rounds')}")
        print(f"  Latency: {result.get('latency_ms')}")
        print(f"  Code length: {len(result.get('code', ''))}")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
