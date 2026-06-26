"""Entry point: read config, run beam search, save results.

Usage:
    python main.py --config config.yaml

Batch experiments:
    for c in configs/*.yaml; do
        python main.py --config "$c" --output "results/$(basename $c .yaml)"
    done

Episodic outer loop (opt-in):
    python main.py --config config.yaml --episodes 5 --episode-iters 4
"""

import argparse
import asyncio
import json
import os
import re
import sys

import torch
import yaml
from pathlib import Path

from triton_backend import Problem, ProfileResult, _normalize_shape, profile as triton_profile, load_problem, adaptive_rel_tol, TOKEN_USAGE
from search import select_candidates, select_candidates_by_direction, update_experiences
from agents import planner, executor, summarizer, unified_editor, determine_applicable_directions, _get_profiler


# ---------------------------------------------------------------------------
# Dispatch plan builder
# ---------------------------------------------------------------------------

def _build_dispatch_plan(sg: dict) -> str:
    """Build a detailed implementation plan for a Fuser subgraph.

    Unlike the old one-liner ``"Implement <type> subgraph: <ops>"``, this
    produces a structured plan that gives the Generator the same level of
    guidance that a Planner would provide during Search.
    """
    lines = []
    lines.append(f"从零实现一个 Triton kernel，完成以下 {sg['type']} 子图的计算。")
    lines.append("")

    # Operation chain
    lines.append("## 操作链")
    for i, op in enumerate(sg.get("ops", [])):
        op_name = op.get("op", "?")
        params = {k: v for k, v in op.items() if k != "op"}
        if params:
            params_str = ", ".join(f"{k}={v}" for k, v in params.items())
            lines.append(f"{i + 1}. {op_name} ({params_str})")
        else:
            lines.append(f"{i + 1}. {op_name}")
    lines.append("")

    # Input/output shapes
    lines.append("## 张量形状")
    for inp in sg.get("inputs", []):
        shape = inp.get("shape", "?")
        dtype = inp.get("dtype", "float32")
        lines.append(f"- 输入 {inp.get('name', 'x')}: shape={shape}, dtype={dtype}")
    out = sg.get("output", {})
    if out:
        lines.append(f"- 输出: shape={out.get('shape', '?')}, dtype={out.get('dtype', 'float32')}")
    lines.append("")

    # Weight shapes
    weights = sg.get("weight_shapes") or {}
    if weights:
        lines.append("## 权重（从 _weights_path 加载）")
        for wname, wshape in weights.items():
            lines.append(f"- {wname}: {wshape}")
        lines.append("")

    # Reference code
    ref = sg.get("reference_code", "")
    if ref:
        lines.append("## 参考实现（PyTorch，仅用于理解计算逻辑）")
        lines.append("```python")
        lines.append(ref.strip())
        lines.append("```")
        lines.append("")

    # Triton-specific guidance
    lines.append("## Triton 实现要点")
    ops_list = [op.get("op", "") for op in sg.get("ops", [])]
    has_matmul = any("linear" in o or "matmul" in o for o in ops_list)
    has_conv = any("conv" in o for o in ops_list)
    has_reduce = any(o in ops_list for o in ("sum", "mean", "max"))
    has_elementwise = any(
        o in ops_list
        for o in ("relu", "gelu", "sigmoid", "tanh", "mish", "leaky_relu",
                   "mul", "add", "div", "sub", "clamp", "softmax")
    )

    if has_matmul:
        lines.append("- 使用 `tl.dot(a, b, allow_tf32=True)` 执行矩阵乘法，利用 Tensor Core 加速")
        lines.append("- 选择合适的 BLOCK_M, BLOCK_N, BLOCK_K 使 shared memory < 99KB")
        lines.append("- 对输入矩阵进行 2D tiling，使用 `tl.load` 加载 tile 到 accumulator")
    if has_conv:
        lines.append("- 卷积操作可以通过 im2col + tl.dot 实现，或使用显式索引计算")
        lines.append("- 注意 stride, padding, dilation 参数的索引偏移")
        lines.append("- Kernel 的 spatial 维度（H, W, D）也应该并行化（使用 2D/3D grid）")
    if has_reduce:
        lines.append("- 归约操作使用 `tl.sum(tile, axis=...)` 在 tile 内完成，跨 tile 结果用 atomic_add")
        lines.append("- 如果归约轴维度很大，考虑多级归约策略")
    if has_elementwise:
        lines.append("- 逐元素操作（激活函数、算术运算）与计算密集型操作融合在同一个 kernel 中")
        lines.append("- 在加载 tile 后、存储结果前执行逐元素操作，避免额外的显存往返")
    lines.append("- `run()` 函数签名必须与参考实现一致")
    lines.append("- 如需加载权重，从 `_weights_path` 读取并缓存到当前 device")
    lines.append("")

    # Concrete BLOCK size recommendations
    if has_matmul:
        lines.append("## 推荐的 tile 大小起点")
        lines.append("- BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32")
        lines.append("- num_warps = 4")
        lines.append("- 如果 shared memory 有余量，可以增大 BLOCK_K 到 64")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Experience builder for unified mode (v5) — replaces the summarizer LLM.
# ---------------------------------------------------------------------------

def _build_experiences_from_results(
    results: list[dict], candidates: list[dict], config: dict,
) -> list[dict]:
    """Build episode-local experiences from unified_editor results.

    Replaces the summarizer() LLM call in unified mode. Each result's
    change_description becomes the experience summary; speedup drives the
    positive/negative split that update_experiences expects. Shape matches
    summarizer() output: {speedup, summary, title} — so optimize_loop's
    lesson distillation (which reads exp.title/summary/speedup) works
    unchanged.
    """
    baseline_latencies = {c.get("code", ""): c.get("latency_ms") for c in candidates}
    experiences = []
    for r in results:
        latency = r.get("latency_ms")
        change_desc = r.get("change_description", "")
        edit_mode = r.get("edit_mode", "?")
        if latency is not None:
            bl = baseline_latencies.get(r.get("baseline_code", ""))
            speedup = (bl / latency) if bl else 1.0
            summary = change_desc or f"{edit_mode} edit, latency={latency:.4f}ms"
            title = f"{edit_mode}: {speedup:.2f}x"
        else:
            speedup = 0.0
            err = str(r.get("error", ""))[:200]
            summary = f"[FAILED {edit_mode}] {change_desc}: {err}" if change_desc else f"[FAILED {edit_mode}] {err}"
            title = f"failed {edit_mode}"
        experiences.append({"speedup": speedup, "summary": summary, "title": title})
    return experiences


# ---------------------------------------------------------------------------
# Reusable search episode runner
# ---------------------------------------------------------------------------

async def run_search_episode(
    initial_candidate: dict,
    problem: Problem,
    config: dict,
    experiences: list[dict] | None = None,
    episode_id: int = 0,
    episode_output_dir: str | None = None,
    persistent_lessons: list[dict] | None = None,
) -> dict:
    """Run one search episode: multiple beam-search iterations over one kernel.

    This is the core unit that the episodic outer loop repeats.  It runs the
    standard Planner → Executor → Summarizer cycle for ``config["iters"]``
    iterations, writing per-iteration checkpoints and returning the final
    candidates together with the updated experience queue.

    Parameters
    ----------
    initial_candidate:
        Seed kernel with keys ``code``, ``solution_path``, ``latency_ms``.
    problem:
        Parsed problem definition (inputs, outputs, reference, …).
    config:
        Full configuration dict (iters, breadth, num_samples, output paths, …).
    experiences:
        Pre-loaded episode-local experience queue.  Pass the output of a
        previous episode to carry short-term memory across runs.
    episode_id:
        Zero-based episode index used for checkpoint naming.  0 = single-shot.
    episode_output_dir:
        Directory for per-episode artefacts.  Defaults to ``config["output_dir"]``.
    persistent_lessons:
        Cross-episode distilled lessons (recipes + anti-patterns).  Injected
        into planner and summarizer prompts to steer the search.

    Returns
    -------
    dict with keys:
        candidates (list[dict])   – final top-K candidate kernels
        experiences (list[dict])  – updated experience queue
        results (list[dict])      – per-iteration summary records
        best_latency_ms (float)   – latency of the best candidate (or None)
    """
    import torch as _torch
    import gc as _gc

    candidates = [initial_candidate]
    if experiences is None:
        experiences = []

    output_dir = episode_output_dir or config["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    # C: 时间预算从 episode 开头算（含二次生成 v3），避免 GLM-5.2 generator 慢导致 search 没到早停就被 shell timeout
    import time as _time
    search_start = _time.time()
    time_budget = config.get("search_time_budget", 0)  # 秒，0=不限

    # If initial kernel is not Triton (e.g. PyTorch stub), generate one first
    if "@triton.jit" not in candidates[0].get("code", ""):
        print("  Initial kernel is not Triton — generating via Generator...")
        try:
            from generator import generate_kernel as _gen
            # level2 用 akg 前端 + shim：_generate_kernel_akg 的 shim 把 ModelNew(seed0) 适配到
            # .pt 权重（按参数顺序+形状 copy 绕过层名不匹配）+ def run，使起点 = AKG 生成结果。
            # 自测 30 题 GroupNorm：v3 退化 reference(1.0×) → akg+shim 1.47× 验证通过。
            gen_config = dict(config)
            # level1 (functional 或 Model 式) → v3：akg verifier 要 import Model + 全张量验证，
            # level1 无 .pt 权重供 shim 适配且张量可能大→OOM。level2+ Compose 失败回退 reference
            # (含 nn.Module + .pt 权重) → akg+shim（06-26 shim）。恢复 06-18 的 L1 v3 / L2+ akg 路由。
            gen_config["gen_mode"] = "v3" if "level1" in config.get("problem", "") else "akg"
            plan = "Generate a correct, high-performance Triton kernel for this computation"
            gen_result = await _gen(problem, candidates[0]["code"], plan, gen_config)
            if gen_result and gen_result.get("code"):
                candidates[0]["code"] = gen_result["code"]
                if gen_result.get("latency_ms"):
                    candidates[0]["latency_ms"] = gen_result["latency_ms"]
                print(f"  Generator ({gen_config['gen_mode']}) → {len(gen_result['code'])} chars, latency={gen_result.get('latency_ms')}ms")
            else:
                print("  Generator failed — continuing with original code")
        except Exception as e:
            print(f"  Generator failed: {e} — continuing with original code")
        _torch.cuda.empty_cache()

    all_results: list[dict] = []

    search_mode = config.get("search_mode", "unified")  # 【兼容】unified (v5) | classic
    print(f"\n[search_mode={search_mode}]")

    # 方向 0：按优化方向组织 beam 前沿（opt-in）。每 episode 1 次 LLM 分类，判定算子适用
    # ①-⑤ 哪些方向 + 每方向一句采样指令。仅 unified 模式生效——classic 不调 unified_editor，
    # 方向无落脚点，方向开关对 classic 为 no-op（见 plan 验证 5）。
    applicable_directions = None
    if search_mode == "unified" and config.get("direction_organized_frontier"):
        applicable_directions = await determine_applicable_directions(
            problem, config,
            candidates[0].get("latency_ms"),
            candidates[0].get("hw_metrics"),
        )
        print(f"[directions] {len(applicable_directions)} applicable: "
              f"{[d['name'] for d in applicable_directions]}")

    for iteration in range(config["iters"]):
        # C: 超时间预算早停，保留已产出 champion，避免 shell timeout (rc=124)
        if time_budget and _time.time() - search_start > time_budget:
            print(f"  ⏰ Search time budget ({time_budget}s) exceeded at iter {iteration+1}/{config['iters']}, early stop (champion preserved)")
            break
        print(f"\n=== Iteration {iteration + 1}/{config['iters']} === (mode={search_mode})")

        if search_mode == "unified":
            # 【融合】unified editor merges planner + executor into one agent.
            results = await unified_editor(
                candidates, experiences, problem, config,
                persistent_lessons=persistent_lessons,
                applicable_directions=applicable_directions,
            )
            print(f"  UnifiedEditor: {len(results)} edits attempted")
            # 【移除】no per-iteration summarizer LLM — experiences come from
            # the agent's own change_description.
            new_experiences = _build_experiences_from_results(results, candidates, config)
            print(f"  Experiences: {len(new_experiences)} (from change_descriptions)")
            num_plans = len(results)  # checkpoint-compat field
        else:
            # 【兼容】classic 3-role path (planner → executor → summarizer), unchanged.
            plans = await planner(candidates, experiences, problem, config,
                                  persistent_lessons=persistent_lessons)
            print(f"  Planner: {len(plans)} plans generated")
            results = await executor(plans, problem, candidates, config)
            print(f"  Executor: {len(results)} implementations profiled")
            new_experiences = await summarizer(results, candidates, config,
                                               persistent_lessons=persistent_lessons)
            print(f"  Summarizer: {len(new_experiences)} experiences extracted")
            num_plans = len(plans)

        # Log successful and failed results (shared)
        successes = [r for r in results if r.get("latency_ms")]
        errors = [r for r in results if r.get("error")]
        if successes:
            best = min(successes, key=lambda r: r["latency_ms"])
            print(f"  Best latency this iter: {best['latency_ms']:.4f} ms (speedup: {best.get('speedup', 'N/A')})")
        if errors:
            first_errors = errors[:3]
            for e in first_errors:
                err_msg = str(e.get("error", ""))[:120]
                print(f"  Error: {e.get('plan_id', '?')} — {err_msg}")

        # unified-mode edit-mode breakdown
        if search_mode == "unified" and successes:
            inc = sum(1 for r in successes if r.get("edit_mode") == "incremental")
            fr = sum(1 for r in successes if r.get("edit_mode") == "full_rewrite")
            print(f"  Edit modes (successful): incremental={inc}, full_rewrite={fr}")

        # 4. Update experience queue
        experiences = update_experiences(
            experiences, new_experiences,
            capacity=config.get("exp_n", 16),
            topk=config.get("topk", 8),
        )

        # 5. Select candidates for next iteration
        if applicable_directions:
            # 方向 0：每方向留最快 patch，按分类器优先级截断到 direction_max_width，
            # free_explore 豁免截断。不按 latency 截断——早期 latency 是差的假设价值代理，
            # 会误杀需多轮才能解锁的高收益方向（如 ⑤ algo-equiv）。
            new_candidates = select_candidates_by_direction(
                results, direction_max_width=config.get("direction_max_width", 3))
        else:
            new_candidates = select_candidates(results, k=config.get("topk_candidates", 2))

        # Fallback: keep previous candidates if nothing new compiles
        if new_candidates:
            candidates = new_candidates
        else:
            print("  No successful new candidates, keeping previous baseline")

        # Force cleanup between iterations to prevent CUDA OOM
        _gc.collect()
        _torch.cuda.empty_cache()

        # Save iteration checkpoint
        iter_data = {
            "episode": episode_id,
            "iteration": iteration + 1,
            "search_mode": search_mode,
            "num_plans": num_plans,
            "num_results": len(results),
            "num_experiences": len(new_experiences),
            "candidates": [
                {
                    "solution_path": c.get("solution_path", ""),
                    "latency_ms": c.get("latency_ms"),
                    "hw_metrics": c.get("hw_metrics"),
                }
                for c in candidates
            ],
        }
        all_results.append(iter_data)

        ckpt_path = Path(output_dir) / f"checkpoint_iter{iteration + 1}.json"
        with open(ckpt_path, "w") as f:
            json.dump(iter_data, f, indent=2)

        print(f"  → Checkpoint saved to {ckpt_path}")

    best_latency = None
    valid = [c.get("latency_ms") for c in candidates if c.get("latency_ms")]
    if valid:
        best_latency = min(valid)

    return {
        "candidates": candidates,
        "experiences": experiences,
        "results": all_results,
        "best_latency_ms": best_latency,
    }


async def main():
    parser = argparse.ArgumentParser(description="AccelOpt-Triton")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--output", type=str, default=None, help="Override output directory")
    parser.add_argument("--problem", type=str, default=None, help="Override problem path")
    parser.add_argument("--initial", type=str, default=None, help="Override initial solution path")
    parser.add_argument("--iters", type=int, default=None, help="[deprecated] Use --rounds instead")
    parser.add_argument("--rounds", type=int, default=None, help="Total optimization rounds")
    parser.add_argument("--episode-span", type=int, default=None, help="Rounds per episode boundary (default: config episode_span)")
    parser.add_argument("--breadth", type=int, default=None, help="Override breadth")
    parser.add_argument("--num-samples", type=int, default=None, help="Override num_samples")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.output:
        config["output_dir"] = args.output
    if args.problem:
        config["problem"] = args.problem
    if args.initial:
        config["initial_solution"] = args.initial
    if args.breadth is not None:
        config["breadth"] = args.breadth
    if args.num_samples is not None:
        config["num_samples"] = args.num_samples

    # Resolve rounds: --rounds > --iters > config rounds > config iters
    total_rounds = args.rounds or args.iters or config.get("rounds") or config.get("iters", 15)
    episode_span = args.episode_span or config.get("episode_span") or total_rounds

    os.makedirs(config["output_dir"], exist_ok=True)

    # Load problem
    problem = load_problem(config["problem"])
    print(f"Problem: {problem.name}")

    # Load initial solution
    initial_path = config["initial_solution"]
    with open(initial_path) as f:
        initial_code = f.read()

    # Level 2+ detection: if source defines a nn.Module, run Fuser + Dispatch + Compose
    is_level2 = "nn.Module" in initial_code
    composed_kernels = None
    if is_level2:
        print("Detected Level 2+ (nn.Module) — running Fuser...")
        try:
            from fuser import extract_subgraphs
            from generator import generate_kernel as gen_kernel

            subgraphs = await extract_subgraphs(initial_code, config)
            print(f"Fuser extracted {len(subgraphs)} subgraphs:")
            for sg in subgraphs:
                print(f"  [{sg['id']}] {sg['type']}: {len(sg.get('ops',[]))} ops, "
                      f"inputs={[i['shape'] for i in sg.get('inputs',[])]}, "
                      f"output={sg.get('output',{}).get('shape')}")

            if not subgraphs:
                print("[Fuser] No subgraphs extracted — falling back to direct optimization on original problem")
                # Skip dispatch/compose, proceed directly to baseline profiling

            # Dispatch: generate kernel for each subgraph
            sub_kernels = []
            for sg in subgraphs:
                print(f"  Dispatching {sg['id']}...")
                ref_code = sg.get("reference_code", "")
                if not ref_code:
                    print(f"    No reference code, skipping")
                    continue

                # Load weights for this subgraph if it has weight_shapes
                sub_weights = None
                if sg.get("weight_shapes"):
                    weights_path = config["initial_solution"].replace("_initial.py", "_weights.pt")
                    if Path(weights_path).exists():
                        raw_weights = torch.load(weights_path, map_location="cuda", weights_only=True)
                        # Map state_dict keys (e.g. "conv_transpose.weight") to
                        # simplified Fuser keys ("weight", "bias") by matching shapes.
                        expected = sg["weight_shapes"]
                        sub_weights = {}
                        for fuser_key, fuser_shape in expected.items():
                            if fuser_shape is None:
                                continue
                            for raw_key, raw_tensor in raw_weights.items():
                                if list(raw_tensor.shape) == fuser_shape:
                                    sub_weights[fuser_key] = raw_tensor
                                    break
                        print(f"    Loaded weights from {weights_path}: {len(sub_weights)}/{len(expected)} tensors mapped")
                    else:
                        print(f"    Weight file not found: {weights_path}")

                # Build subgraph-specific Problem with concrete shapes
                sub_inputs = []
                for inp in sg.get("inputs", []):
                    norm_shape, err = _normalize_shape(inp.get("shape"))
                    if err:
                        print(f"    Subgraph {sg['id']} has non-concrete input shape {inp.get('shape')}: {err}, skipping")
                        break
                    sub_inputs.append({**inp, "shape": norm_shape})
                else:
                    # Only reached if no break (all inputs normalized)
                    sub_output = sg.get("output", {})
                    out_shape, out_err = _normalize_shape(sub_output.get("shape"))
                    sub_problem = Problem(
                        name=f"{problem.name}_{sg['id']}",
                        inputs=sub_inputs,
                        outputs=[{**sub_output, "shape": out_shape}],
                        reference=ref_code,
                    )
                    plan = _build_dispatch_plan(sg)
                    # level2 dispatch 用 v3：akg 的 ModelNew 与子图 def ref(x,weights)+frozen 权重不兼容
                    dispatch_config = dict(config)
                    dispatch_config["gen_mode"] = "v3"
                    result = await gen_kernel(sub_problem, ref_code, plan, dispatch_config, weights=sub_weights)
                    if result:
                        sub_kernels.append({"id": sg["id"], "code": result["code"], "latency_ms": result.get("latency_ms")})
                        lat_str = f"{result['latency_ms']:.4f}" if result.get("latency_ms") else "N/A"
                        print(f"    {sg['id']}: {lat_str} ms")
                    else:
                        print(f"    {sg['id']}: generation failed")
                    continue
                # If we broke out of the for-else, skip this subgraph
                print(f"    {sg['id']}: skipped due to shape issues")

            # Compose: chain sub-kernels into one
            if sub_kernels:
                print(f"Composing {len(sub_kernels)} sub-kernels...")

                # Build remapped weights file with simplified keys for Compose
                compose_weights_path = None
                raw_weights_path = config["initial_solution"].replace("_initial.py", "_weights.pt")
                if Path(raw_weights_path).exists():
                    raw = torch.load(raw_weights_path, map_location="cpu", weights_only=True)
                    unified = {}  # {subgraph_id: {fuser_key: tensor}}
                    for sg in subgraphs:
                        if sg["id"] not in [k["id"] for k in sub_kernels]:
                            continue
                        sg_weights = {}
                        for fuser_key, fuser_shape in (sg.get("weight_shapes") or {}).items():
                            if fuser_shape is None:
                                continue
                            for raw_key, raw_tensor in raw.items():
                                if list(raw_tensor.shape) == fuser_shape:
                                    sg_weights[fuser_key] = raw_tensor
                                    break
                        if sg_weights:
                            unified[sg["id"]] = sg_weights
                    if unified:
                        # Flatten with subgraph-id prefix to avoid key collisions
                        prefixed = {}
                        for sg_id, sg_weights in unified.items():
                            for k, v in sg_weights.items():
                                prefixed[f"{sg_id}/{k}"] = v
                        os.makedirs(config["output_dir"], exist_ok=True)
                        compose_weights_path = str(Path(config["output_dir"]) / "_compose_weights.pt")
                        torch.save(prefixed, compose_weights_path)
                        print(f"  Saved remapped weights for Compose: {compose_weights_path} ({len(prefixed)} tensors)")
                    else:
                        unified = None

                compose_prompt = Path(config["prompt_dir"]) / "compose.txt"
                compose_template = open(str(compose_prompt)).read()
                kernel_list = "\n\n".join(
                    f"### {k['id']}\n```python\n{k['code']}\n```" for k in sub_kernels
                )
                flow = " → ".join(k['id'] for k in sub_kernels)

                # Build weight info for Compose prompt (with prefixed keys)
                weight_lines = ["| subgraph | prefixed_keys |",
                                "|----------|---------------|"]
                for sg in subgraphs:
                    if sg["id"] in [k["id"] for k in sub_kernels]:
                        wkeys = sg.get("weight_shapes") or {}
                        prefixed_keys = [f"{sg['id']}/{k}" for k in wkeys if wkeys[k] is not None]
                        weight_lines.append(f"| {sg['id']} | {prefixed_keys} |")
                weight_info = "\n".join(weight_lines) if len(weight_lines) > 2 else "None (no weights)"

                compose_user = (compose_template
                    .replace("{subgraph_kernels}", kernel_list)
                    .replace("{data_flow}", flow)
                    .replace("{weight_info}", weight_info))

                from openai import AsyncOpenAI as _A
                _fc = config.get("model_frontend", config["model"])
                _client = _A(base_url=_fc["url"], api_key=_fc["api_key"])
                resp = await _client.chat.completions.create(
                    model=_fc["model"],
                    messages=[{"role": "user", "content": compose_user}],
                    temperature=0.3, max_tokens=16000,
                )
                composed = resp.choices[0].message.content or ""
                m = re.search(r"```(?:python)?\s*(.*?)```", composed, re.DOTALL)
                if m:
                    composed_kernels = m.group(1).strip()
                    # Inject correct _weights_path — prefer remapped weights if available
                    real_weights_path = compose_weights_path or config["initial_solution"].replace("_initial.py", "_weights.pt")
                    if Path(real_weights_path).exists():
                        # Remove any existing _weights_path assignment (LLM may hallucinate paths).
                        # 允许缩进：LLM 可能在 run() 内重新赋值 _weights_path = 'weights.pt' (29)
                        composed_kernels = re.sub(
                            r'^[ \t]*_weights_path\s*=\s*.*$',
                            f'_weights_path = {repr(str(real_weights_path))}',
                            composed_kernels,
                            flags=re.MULTILINE,
                        )
                        # Replace all torch.load("...any.pt"...) with torch.load(_weights_path, ...)
                        # 允许 torch.load( 与引号间有空格
                        composed_kernels = re.sub(
                            r'torch\.load\(\s*["\'][^"\']*\.pt["\']',
                            'torch.load(_weights_path',
                            composed_kernels,
                        )
                        # 兜底：LLM 可能用 Path("x.pt")/open("x.pt") 绕过 torch.load 正则 (29)
                        composed_kernels = re.sub(
                            r'(\b(?:Path|open)\()\s*["\'][^"\']*\.pt["\']',
                            r'\1_weights_path',
                            composed_kernels,
                        )
                        # If _weights_path still isn't defined, prepend it after imports
                        if '_weights_path' not in composed_kernels[:500]:
                            composed_kernels = re.sub(
                                r'(import torch.*\n)',
                                f'\\1_weights_path = {repr(str(real_weights_path))}\n',
                                composed_kernels,
                                count=1,
                            )
                    print(f"Composed kernel generated ({len(composed_kernels)} chars)")
                    # Use composed kernel as initial solution
                    initial_code = composed_kernels
                    initial_path = ""
                else:
                    print("Compose: no code block found")
        except Exception as e:
            print(f"Fuser/Dispatch/Compose failed: {e}")
            import traceback; traceback.print_exc()

    # Profile baseline
    print("Profiling baseline...")
    baseline_rtol = adaptive_rel_tol(problem)  # 自适应：level2/level1大K→1e-2，level1小算子→1e-3
    baseline_result = triton_profile(initial_code, problem, timeout_seconds=config.get("timeout_seconds", 300), rel_tol=baseline_rtol)
    baseline_hw_metrics = None
    if baseline_result.latency_ms is not None:
        profiler = _get_profiler(config)
        baseline_hw_metrics = profiler.profile(initial_code, problem, config)
    if baseline_result.latency_ms:
        print(f"Baseline latency: {baseline_result.latency_ms:.4f} ms")
        if baseline_hw_metrics:
            print(f"Baseline HW metrics collected: {len(baseline_hw_metrics)} fields")
    else:
        print(f"Baseline error: {baseline_result.error}")
        # Composed kernel 验证失败（kernel bug 或 reference bug）→ 回退 reference baseline
        # (initial.py)，让 search 继续（run_search_episode 检测非 Triton 会二次生成 v3）。
        # 避免单题 composed kernel 失败直接 sys.exit 拖垮整题。
        ref_path = config["initial_solution"]
        ref_code = open(ref_path).read() if Path(ref_path).exists() else ""
        if ref_code and ref_code != initial_code:
            print(f"Falling back to reference baseline ({ref_path})...")
            initial_code = ref_code
            initial_path = ref_path
            baseline_result = triton_profile(initial_code, problem, timeout_seconds=config.get("timeout_seconds", 300), rel_tol=baseline_rtol)
            baseline_hw_metrics = None
            if baseline_result.latency_ms:
                if config.get("hw_profiler", {}).get("backend") != "noop":
                    profiler = _get_profiler(config)
                    baseline_hw_metrics = profiler.profile(initial_code, problem, config)
                print(f"Reference baseline latency: {baseline_result.latency_ms:.4f} ms")
            else:
                print(f"Reference baseline also failed: {baseline_result.error}")
                sys.exit(1)
        else:
            sys.exit(1)
    # Clear CUDA memory after baseline profiling
    import torch as _torch
    _torch.cuda.empty_cache()

    initial_candidate = {
        "code": initial_code,
        "solution_path": initial_path,
        "latency_ms": baseline_result.latency_ms,
        "hw_metrics": baseline_hw_metrics,
    }

    # Run unified loop (degenerates to one-shot when episode_span >= rounds)
    from optimize_loop import run_episodic_loop

    loop_result = await run_episodic_loop(
        initial_candidate=initial_candidate,
        problem=problem,
        config=config,
        rounds=total_rounds,
        episode_span=episode_span,
        baseline_latency_ms=baseline_result.latency_ms,
    )
    champion = loop_result["champion"]
    candidates = [{
        "code": champion.get("code", ""),
        "latency_ms": champion.get("latency_ms"),
        "solution_path": champion.get("solution_path", ""),
        "hw_metrics": champion.get("hw_metrics"),
    }]
    episode_result = {
        "candidates": candidates,
        "results": loop_result["episodes"],
        "best_latency_ms": champion.get("latency_ms"),
    }

    candidates = episode_result["candidates"]

    # Final output
    final_path = Path(config["output_dir"]) / "final_results.json"
    final_data = {
        "config": {k: v for k, v in config.items() if k != "model"},
        "iterations": episode_result["results"],
        "final_candidates": [
            {
                "code": c.get("code", ""),
                "latency_ms": c.get("latency_ms"),
                "solution_path": c.get("solution_path", ""),
                "hw_metrics": c.get("hw_metrics"),
            }
            for c in candidates
        ],
    }
    with open(final_path, "w") as f:
        json.dump(final_data, f, indent=2)

    print(f"\n=== Token usage ===")
    print(f"  prompt={TOKEN_USAGE['prompt']} completion={TOKEN_USAGE['completion']} total={TOKEN_USAGE['prompt']+TOKEN_USAGE['completion']} calls={TOKEN_USAGE['calls']}")
    print(f"\n=== Done ===")
    print(f"Results saved to {final_path}")
    for c in candidates:
        print(f"  Final candidate latency: {c.get('latency_ms', 'N/A')} ms")


if __name__ == "__main__":
    asyncio.run(main())
