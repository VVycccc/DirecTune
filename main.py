"""Entry point: read config, run beam search, save results.

Usage:
    python main.py --config config.yaml

Batch experiments:
    for c in configs/*.yaml; do
        python main.py --config "$c" --output "results/$(basename $c .yaml)"
    done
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
# Experience builder for unified mode (v5) — replaces the summarizer LLM.
# ---------------------------------------------------------------------------

def _build_experiences_from_results(
    results: list[dict], candidates: list[dict], config: dict,
) -> list[dict]:
    """Build episode-local experiences from unified_editor results.

    Replaces the summarizer() LLM call in unified mode. Each result's
    change_description becomes the experience summary; speedup drives the
    positive/negative split that update_experiences expects. Shape matches
    summarizer() output: {speedup, summary, title}.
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
) -> dict:
    """Run one search episode: multiple beam-search iterations over one kernel.

    This is the core one-shot search primitive (also called directly by
    ``run_l1_simple.py`` / ``run_l1_batch.py``).  It runs the configured
    ``config["iters"]`` iterations of the Planner → Executor → Summarizer
    (or unified_editor) cycle, writing per-iteration checkpoints and returning
    the final candidates together with the updated experience queue.

    Parameters
    ----------
    initial_candidate:
        Seed kernel with keys ``code``, ``solution_path``, ``latency_ms``.
    problem:
        Parsed problem definition (inputs, outputs, reference, …).
    config:
        Full configuration dict (iters, breadth, num_samples, output paths, …).
    experiences:
        Pre-loaded in-search experience queue.  Carries short-term memory
        across iterations within this run.
    episode_id:
        Zero-based index used for checkpoint naming.  0 = single-shot.
    episode_output_dir:
        Directory for artefacts.  Defaults to ``config["output_dir"]``.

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

    # seed 已在 main pipeline 生成（统一入口，1×）；run_search_episode 纯搜索，不再 in-episode 生成。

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
            plans = await planner(candidates, experiences, problem, config)
            print(f"  Planner: {len(plans)} plans generated")
            results = await executor(plans, problem, candidates, config)
            print(f"  Executor: {len(results)} implementations profiled")
            new_experiences = await summarizer(results, candidates, config)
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
    parser = argparse.ArgumentParser(description="DirecTune")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--output", type=str, default=None, help="Override output directory")
    parser.add_argument("--problem", type=str, default=None, help="Override problem path")
    parser.add_argument("--initial", type=str, default=None, help="Override initial solution path")
    parser.add_argument("--rounds", type=int, default=None, help="Total optimization rounds")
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

    # Resolve rounds: --rounds > config rounds (default 15).
    # run_search_episode reads config["iters"] as the per-run iteration count.
    total_rounds = args.rounds or config.get("rounds") or 15
    config["iters"] = total_rounds

    os.makedirs(config["output_dir"], exist_ok=True)

    # Load problem
    problem = load_problem(config["problem"])
    print(f"Problem: {problem.name}")

    # Load initial solution
    initial_path = config["initial_solution"]
    with open(initial_path) as f:
        initial_code = f.read()

    # --- 统一入口（单路径）---
    # 以前按 "nn.Module" in initial_code 分 Fuser 路径 vs direct，导致 Model 式 level1
    # （有 nn.Module 但无 .pt 权重，91/100 level1）误走 Fuser → Dispatch v3 生成 + Compose
    # 丢 @triton.jit → in-episode 二次 v3 生成（2×）→ GLM-5.2 慢下超时。现统一成一条：
    # baseline def run → 1× seed 生成（按 level 选 v3/akg）→ search。Fuser 退役（fuser.py 留代码不删）。
    # gen_mode：level1 → v3（akg verifier 要 import Model + 全张量验证，level1 无 .pt 权重会
    #   ImportError/OOM）；level2+ → akg+shim（_generate_kernel_akg 适配 .pt frozen 权重，06-26 验证）。
    gen_mode = "v3" if "level1" in config.get("problem", "") else "akg"

    # Profile baseline（def run reference，PyTorch 算；统一入口下 initial_code 恒为 reference）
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
        # reference baseline 必须能跑；失败说明 problem reference 本身有 bug（如 24 logsoftmax）。
        # 统一入口下无 Compose 回退分支（旧逻辑：composed kernel 失败→回退 reference）。
        print(f"Baseline error: {baseline_result.error}")
        sys.exit(1)
    torch.cuda.empty_cache()

    # 生成 Triton seed（1×，统一入口；旧 in-episode 生成已从 run_search_episode 移除此处）。
    # seed 失败 → 保留 reference seed，unified_editor full_rewrite 兜底（同 68/53 旧路径）。
    seed_code = initial_code
    seed_latency = baseline_result.latency_ms
    if "@triton.jit" not in initial_code:
        print(f"Generating Triton seed (gen_mode={gen_mode})...")
        try:
            from generator import generate_kernel as _gen
            gen_config = dict(config)
            gen_config["gen_mode"] = gen_mode
            plan = "Generate a correct, high-performance Triton kernel for this computation"
            gen_result = await _gen(problem, initial_code, plan, gen_config)
            if gen_result and gen_result.get("code"):
                seed_code = gen_result["code"]
                seed_latency = gen_result.get("latency_ms", baseline_result.latency_ms)
                print(f"Generator ({gen_mode}) → {len(seed_code)} chars, latency={seed_latency}ms")
            else:
                print(f"Generator ({gen_mode}) failed — continuing with reference seed")
        except Exception as e:
            print(f"Generator failed: {e} — continuing with reference seed")
        torch.cuda.empty_cache()
    else:
        print("Initial code is already Triton — skipping seed generation")

    initial_candidate = {
        "code": seed_code,
        "solution_path": initial_path,
        "latency_ms": seed_latency,
        "hw_metrics": baseline_hw_metrics,
    }

    # Run one-shot search. run_search_episode is the reusable primitive (also
    # called directly by run_l1_simple.py / run_l1_batch.py); config["iters"]=rounds.
    episode_result = await run_search_episode(
        initial_candidate=initial_candidate,
        problem=problem,
        config=config,
        experiences=[],
        episode_id=0,
        episode_output_dir=config["output_dir"],
    )

    # Champion = fastest correct candidate. The seed is carried in candidates,
    # so when no edit improves, the seed is retained (no regression).
    candidates = episode_result["candidates"]
    valid = [c for c in candidates if c.get("latency_ms") is not None]
    if valid:
        champion = min(valid, key=lambda c: c["latency_ms"])
    else:
        champion = candidates[0] if candidates else initial_candidate
    candidates = [champion]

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
