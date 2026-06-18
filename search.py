"""Beam search utilities — candidate selection and experience memory.

The main beam search loop lives in ``main.py:run_search_episode()``.
"""

from typing import Any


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
