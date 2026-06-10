"""Pure beam search logic — no I/O, no LLM calls, no Triton specifics."""

import random
from typing import Any


def beam_search(
    problem: Any,
    initial_code: str,
    config: dict,
    planner_fn,
    executor_fn,
    summarizer_fn,
) -> list[dict]:
    """Beam search main loop. Returns best candidates from final iteration.

    All agent behavior is injected via planner_fn/executor_fn/summarizer_fn
    so search logic stays pure and testable.
    """
    candidates: list[dict] = [{
        "code": initial_code,
        "solution_path": config.get("initial_solution", ""),
        "latency_ms": None,
    }]
    experiences: list[dict] = []

    for iteration in range(config["iters"]):
        print(f"\n=== Iteration {iteration + 1}/{config['iters']} === candidates={len(candidates)} experiences={len(experiences)}")

        # 1. Planner: generate optimization plans per candidate
        plans = planner_fn(candidates, experiences, config)

        # 2. Executor: implement + profile each plan
        executor_results = executor_fn(plans, problem, candidates, config)

        # 3. Summarizer: extract optimization experiences
        new_experiences = summarizer_fn(executor_results, candidates, config)

        # 4. Update experience queue
        experiences = update_experiences(
            experiences, new_experiences,
            capacity=config.get("exp_n", 16),
            topk=config.get("topk", 8),
        )

        # 5. Select candidates for next iteration
        candidates = select_candidates(
            executor_results,
            k=config.get("topk_candidates", 2),
        )

        best_lat = min(c["latency_ms"] for c in candidates if c.get("latency_ms"))
        print(f"Iteration {iteration + 1} best latency: {best_lat:.4f} ms")

    return candidates


# ---------------------------------------------------------------------------
# Candidate selection
# ---------------------------------------------------------------------------

def select_candidates(
    executor_results: list[dict],
    k: int = 2,
) -> list[dict]:
    """Select top-k candidates by latency.

    For each (baseline, branch) group, picks the best representative,
    then returns the overall top-k by latency.

    The returned candidate records keep the core fields needed by later
    planner/summarizer iterations, including optional hardware metrics.
    """
    # Group by (baseline, branch_id)
    groups: dict[tuple, list[dict]] = {}
    for r in executor_results:
        if r.get("error") or r.get("latency_ms") is None:
            continue
        key = (r.get("baseline_code", ""), r.get("branch_id", ""))
        groups.setdefault(key, []).append(r)

    # Best per group
    best_per_group = []
    for items in groups.values():
        best = min(items, key=lambda x: x["latency_ms"])
        best_per_group.append({
            "code": best.get("code", ""),
            "solution_path": best.get("solution_path", ""),
            "latency_ms": best.get("latency_ms"),
            "speedup": best.get("speedup"),
            "hw_metrics": best.get("hw_metrics"),
            "compiled": best.get("compiled"),
            "correct": best.get("correct"),
            "runnable": best.get("runnable"),
            "plan_id": best.get("plan_id"),
            "branch_id": best.get("branch_id"),
            "baseline_code": best.get("baseline_code", ""),
        })

    # Top-k overall
    best_per_group.sort(key=lambda x: x["latency_ms"])
    return best_per_group[:k]


# ---------------------------------------------------------------------------
# Experience memory
# ---------------------------------------------------------------------------

def update_experiences(
    old: list[dict],
    new: list[dict],
    capacity: int = 16,
    topk: int = 8,
) -> list[dict]:
    """Capped queue: combine old top-K experiences with new, trim to capacity."""
    # Select top-k positive + negative from new
    positive = [e for e in new if e.get("speedup", 0) > 1.0]
    negative = [e for e in new if e.get("speedup", 0) < 1.0]

    positive.sort(key=lambda x: x.get("speedup", 0), reverse=True)
    negative.sort(key=lambda x: x.get("speedup", 0))

    half = topk // 2
    selected = positive[:half] + negative[:half]

    # Combine with old, trim to capacity
    combined = old + selected
    if len(combined) > capacity:
        # Keep most recent (new items at the end)
        combined = combined[-capacity:]

    return combined


def filter_experiences(
    executor_results: list[dict],
    max_threshold: float = 1.04,
    min_threshold: float = 1.15,
) -> tuple[list[dict], list[dict]]:
    """Split executor results into positive (speedup > max_threshold)
    and negative (speedup < 1/min_threshold) plans."""
    # Aggregate by plan_id: pick best sample per plan
    plan_results: dict[str, list[dict]] = {}
    for r in executor_results:
        if r.get("error") or r.get("speedup") is None:
            continue
        pid = r.get("plan_id", "")
        plan_results.setdefault(pid, []).append(r)

    # Best sample per plan (highest speedup if >1, else lowest)
    plans: list[dict] = []
    for pid, samples in plan_results.items():
        speedups = [s["speedup"] for s in samples]
        if max(speedups) > 1.0:
            idx = speedups.index(max(speedups))
        else:
            idx = speedups.index(min(speedups))
        plans.append(samples[idx])

    # Filter by thresholds
    positive = [p for p in plans if p["speedup"] > max_threshold]
    negative = [p for p in plans if p["speedup"] < 1.0 / min_threshold]

    positive.sort(key=lambda x: x["speedup"], reverse=True)
    negative.sort(key=lambda x: x["speedup"])

    return positive, negative
