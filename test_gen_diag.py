"""Diagnostic: manually test Generator for one specific problem with full error output.

Usage:
    cd /home/wangyichen/accelopt-triton
    CUDA_VISIBLE_DEVICES=0 /home/wangyichen/miniconda3/envs/forge/bin/python3 test_gen_diag.py --name 19_relu
"""

import argparse
import asyncio
import json
import sys
import traceback
import yaml
from pathlib import Path

from triton_backend import Problem, load_problem, anti_pytorch_check, compile_triton, run_isolated_validation
from generator import generate_kernel, _extract_code, _chat
from openai import AsyncOpenAI


async def diagnose(name: str, config: dict):
    json_path = f"problems/kb_level1/{name}.json"
    problem = load_problem(json_path)
    initial_path = f"problems/kb_level1/{name}_initial.py"
    with open(initial_path) as f:
        baseline_code = f.read()

    print(f"Problem: {problem.name}")
    print(f"Inputs: {[(i['name'], i['shape'], i['dtype']) for i in problem.inputs]}")
    print(f"Outputs: {[(o['name'], o['shape'], o['dtype']) for o in problem.outputs]}")
    print(f"Reference: {problem.reference.strip()}")
    print(f"Initial code: {baseline_code.strip()}")
    print()

    # Patch known bugs in reference code
    reference_source = problem.reference.strip()
    if 'self.' in reference_source:
        print("  ⚠  Reference contains 'self.' — patching to remove")
        reference_source = reference_source.replace('self.eps', '1e-8')
        print(f"  Patched: {reference_source.strip()}")

    # Build plan
    lines = [
        f"从零实现一个 Triton kernel: {problem.name}",
        "",
        "## 张量形状",
    ]
    for inp in problem.inputs:
        shape = inp.get("shape")
        shape_str = "scalar" if shape is None else repr(shape)
        lines.append(f"- 输入 {inp.get('name', 'x')}: {shape_str} ({inp.get('dtype', 'float32')})")
    for out in problem.outputs:
        shape = out.get("shape")
        shape_str = "scalar" if shape is None else repr(shape)
        lines.append(f"- 输出: {shape_str} ({out.get('dtype', 'float32')})")
    lines.append("")
    lines.append("## 参考实现 (PyTorch)")
    lines.append("```python")
    lines.append(reference_source)
    lines.append("```")
    lines.append("")
    lines.append("## Triton 实现要点")
    lines.append("- 使用 @triton.jit，不使用 autotune")
    lines.append("- run() 入口签名与参考实现一致")
    lines.append("")

    plan = "\n".join(lines)

    # Manually run the v3 generation flow for debugging
    model_cfg = config.get("model_frontend", config["model"])
    prompt_dir = Path(config["prompt_dir"])
    max_refinements = config.get("gen_refinement_rounds", 4)
    temperature = config.get("gen_temperature", 0.7)

    # Load prompts
    system = open(str(prompt_dir / "generate_v3_system.txt")).read()
    if "{triton_api_ref}" in system:
        ref_path = prompt_dir / "triton_api_reference.md"
        if ref_path.exists():
            system = system.replace("{triton_api_ref}", open(str(ref_path)).read())

    user_template = open(str(prompt_dir / "generate_v3_user.txt")).read()
    user = user_template.replace("{optimization_plan}", plan)
    user = user.replace("{kernel_code}", reference_source)
    user = user.replace("{rag_examples}", "")

    print(f"=== System prompt ({len(system)} chars) ===")
    print(f"=== User prompt ({len(user)} chars) ===")

    # Call LLM
    print("\n--- Calling LLM... ---")
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])
    code = await _chat(client, model_cfg["model"], system, user, temperature)
    if code is None:
        print("LLM call FAILED")
        return
    code = _extract_code(code)
    if code is None:
        print("Code extraction FAILED (no ```python block)")
        return

    print(f"Generated code: {len(code)} chars")
    print(code[:500])
    print("...")

    # Anti-PyTorch check
    violation = anti_pytorch_check(code)
    if violation:
        print(f"\nAnti-PyTorch: {violation}")
    else:
        print("\nAnti-PyTorch: PASS")

    # Compile
    fn, err = compile_triton(code)
    if fn is None:
        print(f"\nCompile ERROR: {err}")
    else:
        print(f"\nCompile: PASS")

    # Validate
    print("\n--- Running isolated validation... ---")
    validation = run_isolated_validation(
        kernel_source=code,
        reference_source=reference_source,
        problem=problem,
        rel_tol=1e-3,
        abs_tol=1e-5,
        timeout_seconds=120,
        device="cuda",
    )

    if validation.success:
        print("Validation: PASS")
    else:
        print(f"Validation: FAIL ({validation.failure_kind})")
        print(f"  stdout: {(validation.stdout or '')[-500:]}")
        print(f"  stderr: {(validation.stderr or '')[-500:]}")
        print(f"  details: {json.dumps(validation.details, indent=2, default=str)[:1000]}")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, required=True)
    args = parser.parse_args()

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    await diagnose(args.name, config)


if __name__ == "__main__":
    asyncio.run(main())
