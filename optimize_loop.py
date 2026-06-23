"""Unified optimization loop around the Search stage.

Automatically manages episode boundaries: every ``episode_span`` rounds the system
distills cross-episode lessons, updates the champion, checks for plateaus, and
persists artefacts.  Between boundaries it runs normal planner→executor→summarizer
cycles.

Usage::

    python main.py --config config.yaml --rounds 20 --episode-span 4
    python optimize_loop.py --config config.yaml --rounds 20
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import sys
import time
import yaml
from pathlib import Path
from typing import Any

from triton_backend import Problem, profile as triton_profile, load_problem
from main import run_search_episode
from episode_store import (
    load_lessons,
    save_lessons,
    append_lesson,
    write_lessons_markdown,
    load_champion,
    save_champion,
    update_champion,
    init_episode_dir,
    save_episode_summary,
    load_episode_summaries,
    distill_lessons_from_episode,
    detect_plateau,
)


# ---------------------------------------------------------------------------
# Top-level episodic loop
# ---------------------------------------------------------------------------

async def run_episodic_loop(
    initial_candidate: dict,
    problem: Problem,
    config: dict,
    *,
    rounds: int = 15,
    episode_span: int | None = None,
    baseline_latency_ms: float | None = None,
) -> dict:
    """Run the unified optimisation loop with automatic episode boundaries.

    Every ``episode_span`` rounds the system distills cross-episode lessons,
    updates the champion, checks for plateaus, and persists artefacts.  Between
    boundaries it runs normal planner→executor→summarizer cycles.

    Parameters
    ----------
    initial_candidate:
        Seed kernel (code, solution_path, latency_ms).
    problem:
        Parsed problem definition.
    config:
        Full configuration dict.
    rounds:
        Total optimization rounds.  When episode_span >= rounds the behaviour
        degenerates to a single-episode (one-shot) run.
    episode_span:
        Rounds per episode boundary.  Defaults to ``config["episode_span"]``
        or ``rounds`` (one-shot) if unset.
    baseline_latency_ms:
        Baseline latency.  Defaults to the initial candidate's latency.

    Returns
    -------
    dict with keys: champion, episodes, lessons, stuck_events
    """
    output_root = config.get("output_dir", "output")
    strategy_root = config.get("strategy_root", str(Path(output_root) / "_strategies"))
    lessons_path = Path(output_root) / "lessons.json"
    lessons_md_path = Path(output_root) / "LESSONS.md"
    champion_path = Path(output_root) / "champion.json"
    max_lessons = config.get("max_lessons", 50)
    plateau_window = config.get("plateau_window", 3)
    plateau_marginal = config.get("plateau_marginal_speedup", 1.01)
    plateau_failure = config.get("plateau_high_failure_rate", 0.7)

    if episode_span is None:
        episode_span = config.get("episode_span") or rounds  # default: one-shot

    if baseline_latency_ms is None:
        baseline_latency_ms = initial_candidate.get("latency_ms")

    # --- Load persistent state ---
    persistent_lessons = load_lessons(lessons_path)
    champion = load_champion(champion_path)
    if champion is None:
        champion = {
            "code": initial_candidate.get("code", ""),
            "latency_ms": initial_candidate.get("latency_ms"),
            "episode_id": 0,
            "solution_path": initial_candidate.get("solution_path", ""),
            "speedup_vs_baseline": 1.0,
            "history": [],
            "timestamp": time.time(),
        }
        save_champion(champion, champion_path)

    # --- Load cross-problem global lessons for this op_type ---
    op_type = _get_op_type(problem, config)
    global_lessons = _load_global_lessons(op_type, strategy_root)

    episode_summaries: list[dict] = []
    stuck_events: list[dict] = []
    experiences_carry: list[dict] = []

    actual_episodes = max(1, (rounds + episode_span - 1) // episode_span)
    print(f"\n{'='*60}")
    print(f"Unified Loop: {rounds} rounds, episode boundary every ~{episode_span} rounds")
    print(f"  → ~{actual_episodes} episode(s)")
    print(f"Baseline latency: {baseline_latency_ms:.4f} ms")
    print(f"Champion: {champion.get('latency_ms', 'N/A')} ms")
    if global_lessons:
        print(f"Global lessons (op_type={op_type}): {len(global_lessons)} loaded")
    print(f"{'='*60}")

    consumed = 0
    ep = 1
    while consumed < rounds:
        remaining = rounds - consumed
        ep_iters = min(episode_span, remaining)
        print(f"\n{'#'*60}")
        print(f"# EPISODE {ep}/{actual_episodes}  ({ep_iters} rounds, {consumed}/{rounds} done)")
        print(f"{'#'*60}")

        # --- Plateau detection & steering ---
        plateau = detect_plateau(
            output_root,
            window=plateau_window,
            marginal_threshold=plateau_marginal,
            high_failure_rate=plateau_failure,
        )
        ep_config = copy.deepcopy(config)
        ep_config["iters"] = ep_iters

        if plateau["is_stuck"]:
            print(f"  ⚠ PLATEAU DETECTED: {plateau['reason']}")
            stuck_events.append({
                "episode": ep,
                "detection": plateau,
                "timestamp": time.time(),
            })
            _apply_plateau_overrides(ep_config, plateau, persistent_lessons)
        else:
            print(f"  Status: {plateau['reason']}")

        # --- Run one search episode ---
        ep_dir = init_episode_dir(output_root, ep)

        # Seed candidates from champion (not the raw initial candidate)
        ep_initial = {
            "code": champion["code"],
            "solution_path": champion.get("solution_path", ""),
            "latency_ms": champion.get("latency_ms"),
            "hw_metrics": champion.get("hw_metrics"),
        }

        # Merge per-problem persistent lessons + cross-problem global lessons
        all_lessons = _merge_lessons(persistent_lessons, global_lessons)

        episode_result = await run_search_episode(
            initial_candidate=ep_initial,
            problem=problem,
            config=ep_config,
            experiences=experiences_carry,
            episode_id=ep,
            episode_output_dir=str(ep_dir),
            persistent_lessons=all_lessons,
        )

        candidates = episode_result["candidates"]
        best_lat = episode_result["best_latency_ms"]

        # --- Build episode summary ---
        num_successes = sum(1 for r in episode_result["results"] for _ in [0])
        num_failures = 0
        for r in episode_result["results"]:
            num_failures += r.get("num_results", 0) - r.get("num_plans", 0)  # rough estimate
        # Better: count from the last iteration
        last_iter = episode_result["results"][-1] if episode_result["results"] else {}
        num_candidates = last_iter.get("num_results", 0)
        num_plans = last_iter.get("num_plans", 0)
        num_failures = max(0, num_plans - (len(candidates) if candidates else 0))

        speedup_vs_baseline = baseline_latency_ms / best_lat if best_lat and baseline_latency_ms else None
        speedup_vs_champion = (
            champion.get("latency_ms", 0) / best_lat
            if best_lat and champion.get("latency_ms")
            else None
        )

        episode_summary = {
            "episode_id": ep,
            "best_latency_ms": best_lat,
            "baseline_latency_ms": baseline_latency_ms,
            "speedup_vs_baseline": round(speedup_vs_baseline, 4) if speedup_vs_baseline else None,
            "speedup_vs_champion": round(speedup_vs_champion, 4) if speedup_vs_champion else None,
            "num_candidates": num_candidates,
            "num_failures": num_failures,
            "num_lessons_distilled": len(episode_result.get("experiences", [])),
            "plateau_detected": plateau["is_stuck"],
            "config_snapshot": {
                "iters": ep_config["iters"],
                "breadth": ep_config.get("breadth"),
                "num_samples": ep_config.get("num_samples"),
            },
            "timestamp": time.time(),
        }
        save_episode_summary(episode_summary, ep_dir)
        episode_summaries.append(episode_summary)

        # --- Distill persistent lessons ---
        # Primary: rule-based distillation from episode outcomes
        new_lessons = distill_lessons_from_episode(episode_result, ep, episode_summary)
        for lesson in new_lessons:
            append_lesson(lesson, lessons_path, max_lessons=max_lessons)
            persistent_lessons.append(lesson)

        # Secondary: also persist the LLM-summarized experiences as lightweight lessons
        llm_experiences = episode_result.get("experiences", [])
        for exp in llm_experiences[-3:]:  # Most recent 3
            sp = exp.get("speedup", 1.0)
            lesson = {
                "title": exp.get("title", f"Episode {ep} experience"),
                "strategy": exp.get("summary", ""),
                "evidence": {"episode": ep, "speedup": sp},
                "anti_pattern": sp < 1.0,
                "suggested_focus": "",
                "timestamp": time.time(),
            }
            append_lesson(lesson, lessons_path, max_lessons=max_lessons)
            persistent_lessons.append(lesson)

        # --- Update champion ---
        best_candidate = None
        if candidates:
            best_candidate = min(
                (c for c in candidates if c.get("latency_ms")),
                key=lambda c: c["latency_ms"],
                default=None,
            )

        if best_candidate:
            champion = update_champion(
                best_candidate, ep, baseline_latency_ms, champion_path,
            )

        # --- Log progress ---
        print(f"\n  Episode {ep} summary:")
        print(f"    Best latency: {best_lat:.4f} ms" if best_lat else "    Best latency: N/A")
        print(f"    Speedup vs baseline: {speedup_vs_baseline:.2f}×" if speedup_vs_baseline else "")
        print(f"    Champion latency: {champion.get('latency_ms', 'N/A'):.4f} ms" if champion.get('latency_ms') else "")
        print(f"    Lessons: {len(new_lessons)} rule-based + {len(llm_experiences)} LLM = {len(persistent_lessons)} total")
        print(f"    Output: {ep_dir}")

        # --- Flush new lessons to global strategy library ---
        _save_to_global_library(new_lessons, op_type, strategy_root)

        # --- Carry episode-local experiences forward + advance counters ---
        experiences_carry = episode_result.get("experiences", [])
        consumed += ep_iters
        ep += 1

    # --- Write human-readable LESSONS.md ---
    write_lessons_markdown(persistent_lessons, lessons_md_path)

    # --- Write final report ---
    report_path = Path(output_root) / "episodic_report.json"
    report = {
        "baseline_latency_ms": baseline_latency_ms,
        "total_rounds": rounds,
        "episode_span": episode_span,
        "episodes_run": len(episode_summaries),
        "final_champion_latency_ms": champion.get("latency_ms"),
        "final_speedup_vs_baseline": (
            baseline_latency_ms / champion["latency_ms"]
            if champion.get("latency_ms") and baseline_latency_ms
            else None
        ),
        "num_persistent_lessons": len(persistent_lessons),
        "num_stuck_events": len(stuck_events),
        "episode_summaries": episode_summaries,
        "stuck_events": stuck_events,
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Loop complete.  {rounds} rounds → {len(episode_summaries)} episodes")
    print(f"  Champion: {champion.get('latency_ms', 'N/A'):.4f} ms" if champion.get('latency_ms') else "")
    print(f"  Lessons: {len(persistent_lessons)} persisted → {lessons_md_path}")
    print(f"  Report: {report_path}")
    print(f"{'='*60}")

    return {
        "champion": champion,
        "episodes": episode_summaries,
        "lessons": persistent_lessons,
        "stuck_events": stuck_events,
    }


# ---------------------------------------------------------------------------
# Plateau steering helpers
# ---------------------------------------------------------------------------

def _apply_plateau_overrides(
    ep_config: dict,
    plateau: dict,
    persistent_lessons: list[dict],
) -> None:
    """Mutate *ep_config* in-place based on plateau detection signals."""
    overrides = plateau.get("config_overrides", {})

    if overrides.get("suggest_broader_breadth"):
        old = ep_config.get("breadth", 4)
        ep_config["breadth"] = min(old * 2, 16)
        print(f"  → Steering: breadth {old} → {ep_config['breadth']}")

    if overrides.get("suggest_smaller_iters"):
        old = ep_config.get("iters", 5)
        ep_config["iters"] = max(old // 2, 2)
        print(f"  → Steering: iters {old} → {ep_config['iters']}")

    if overrides.get("suggest_higher_temperature"):
        print(f"  → Steering: higher generation temperature (0.7 → 0.9)")

    if overrides.get("inject_anti_patterns"):
        anti = [l for l in persistent_lessons if l.get("anti_pattern")]
        if anti:
            print(f"  → Steering: injecting {len(anti)} anti-pattern warnings")

    # Store emphasis hints for the planner prompt builder
    emphasis = overrides.get("planner_emphasis", "")
    if emphasis:
        ep_config["_planner_emphasis"] = emphasis


# ---------------------------------------------------------------------------
# Strategy library helpers
# ---------------------------------------------------------------------------

def _get_op_type(problem: Problem, config: dict) -> str:
    """Infer op_type from problem (prefer explicit field, fall back to name heuristics)."""
    # Problem objects may carry metadata via config
    raw = getattr(problem, "op_type", None)
    if raw:
        return raw
    # Fallback: use convention from problem name
    name = getattr(problem, "name", "")
    return config.get("op_type", name)


def _strategy_dir(strategy_root: str | Path) -> Path:
    p = Path(strategy_root)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_global_lessons(op_type: str, strategy_root: str | Path) -> list[dict]:
    """Load cross-problem lessons for *op_type* from the global strategy library."""
    path = _strategy_dir(strategy_root) / "by_op_type" / f"{op_type}.json"
    if not path.exists():
        return []
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def _save_to_global_library(lessons: list[dict], op_type: str, strategy_root: str | Path) -> None:
    """Append *lessons* to the global strategy library for *op_type*."""
    if not lessons:
        return
    root = _strategy_dir(strategy_root)
    by_type = root / "by_op_type"
    by_type.mkdir(parents=True, exist_ok=True)
    path = by_type / f"{op_type}.json"
    existing = _load_global_lessons(op_type, strategy_root)
    existing.extend(lessons)
    # Cap at max_lessons * 2 (global library can be larger)
    max_global = 200
    if len(existing) > max_global:
        existing = existing[-max_global:]
    with open(path, "w") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)
    # Also maintain a merged all-lessons file
    all_path = root / "lessons.json"
    all_lessons = []
    for fpath in sorted(by_type.glob("*.json")):
        try:
            all_lessons.extend(json.load(open(fpath)))
        except Exception:
            pass
    with open(all_path, "w") as f:
        json.dump(all_lessons[-max_global:], f, indent=2, ensure_ascii=False)


def _merge_lessons(local: list[dict], global_: list[dict]) -> list[dict]:
    """Merge local + global lessons, simple dedup by title prefix."""
    seen_titles = set()
    merged = []
    for lesson in local + global_:
        title = lesson.get("title", "")[:80]
        if title not in seen_titles:
            seen_titles.add(title)
            merged.append(lesson)
    return merged


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

async def main_episodic():
    parser = argparse.ArgumentParser(description="AccelOpt-Triton Unified Loop")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--output", type=str, default=None, help="Override output directory")
    parser.add_argument("--problem", type=str, default=None, help="Override problem path")
    parser.add_argument("--initial", type=str, default=None, help="Override initial solution path")
    parser.add_argument("--rounds", type=int, default=None, help="Total optimization rounds")
    parser.add_argument("--episode-span", type=int, default=None, help="Rounds per episode boundary")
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

    os.makedirs(config["output_dir"], exist_ok=True)

    # Load problem
    problem = load_problem(config["problem"])
    print(f"Problem: {problem.name}")

    # Load initial solution
    initial_path = config["initial_solution"]
    with open(initial_path) as f:
        initial_code = f.read()

    # Level 2+ detection (same as main.py)
    is_level2 = "nn.Module" in initial_code
    if is_level2:
        print("Detected Level 2+ (nn.Module) — running Fuser...")
        try:
            from fuser import extract_subgraphs
            from generator import generate_kernel as gen_kernel

            subgraphs = await extract_subgraphs(initial_code, config)
            print(f"Fuser extracted {len(subgraphs)} subgraphs")

            sub_kernels = []
            for sg in subgraphs:
                print(f"  Dispatching {sg['id']}...")
                ref_code = sg.get("reference_code", "")
                if not ref_code:
                    continue
                plan = f"Implement {sg['type']} subgraph: {sg.get('ops',[])}"
                # level2 dispatch 用 v3（akg 的 ModelNew 与子图 def ref()+frozen 权重不兼容）
                dispatch_config = dict(config)
                dispatch_config["gen_mode"] = "v3"
                result = await gen_kernel(problem, ref_code, plan, dispatch_config)
                if result:
                    sub_kernels.append({"id": sg["id"], "code": result["code"], "latency_ms": result.get("latency_ms")})

            if sub_kernels:
                print(f"Composing {len(sub_kernels)} sub-kernels...")
                import re
                compose_prompt = Path(config["prompt_dir"]) / "compose.txt"
                compose_template = open(str(compose_prompt)).read()
                kernel_list = "\n\n".join(
                    f"### {k['id']}\n```python\n{k['code']}\n```" for k in sub_kernels
                )
                flow = " → ".join(k['id'] for k in sub_kernels)

                weight_lines = ["| subgraph | weight_keys |",
                                "|----------|-------------|"]
                for sg in subgraphs:
                    if sg["id"] in [k["id"] for k in sub_kernels]:
                        wkeys = list(sg.get("weight_shapes", {}).keys()) if sg.get("weight_shapes") else []
                        weight_lines.append(f"| {sg['id']} | {wkeys} |")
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
                    initial_code = m.group(1).strip()
                    # Inject correct _weights_path — nuke any LLM-fabricated paths
                    real_weights_path = config["initial_solution"].replace("_initial.py", "_weights.pt")
                    if Path(real_weights_path).exists():
                        initial_code = re.sub(
                            r'^_weights_path\s*=\s*.*$',
                            f'_weights_path = {repr(str(real_weights_path))}',
                            initial_code,
                            flags=re.MULTILINE,
                        )
                        initial_code = re.sub(
                            r'torch\.load\(["\'][^"\']*\.pt["\']',
                            'torch.load(_weights_path',
                            initial_code,
                        )
                        if '_weights_path' not in initial_code[:500]:
                            initial_code = re.sub(
                                r'(import torch.*\n)',
                                f'\\1_weights_path = {repr(str(real_weights_path))}\n',
                                initial_code,
                                count=1,
                            )
                    print(f"Composed kernel generated ({len(initial_code)} chars)")
        except Exception as e:
            print(f"Fuser/Dispatch/Compose failed: {e}")

    # Profile baseline
    print("Profiling baseline...")
    baseline_rtol = 1e-2 if is_level2 else 1e-3
    baseline_result = triton_profile(initial_code, problem, timeout_seconds=config.get("timeout_seconds", 300), rel_tol=baseline_rtol)
    if baseline_result.latency_ms:
        print(f"Baseline latency: {baseline_result.latency_ms:.4f} ms")
    else:
        print(f"Baseline error: {baseline_result.error}")
        sys.exit(1)

    import torch as _torch
    _torch.cuda.empty_cache()

    initial_candidate = {
        "code": initial_code,
        "solution_path": initial_path,
        "latency_ms": baseline_result.latency_ms,
    }

    # Run unified loop
    total_rounds = args.rounds or config.get("rounds", config.get("iters", 15))
    result = await run_episodic_loop(
        initial_candidate=initial_candidate,
        problem=problem,
        config=config,
        rounds=total_rounds,
        episode_span=args.episode_span,
        baseline_latency_ms=baseline_result.latency_ms,
    )

    return result


if __name__ == "__main__":
    asyncio.run(main_episodic())
