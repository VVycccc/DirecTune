"""Persistent lesson and champion storage for the episodic outer loop.

Keeps cross-episode knowledge separate from the episode-local experience queue
in ``search.py``.  Every function is synchronous I/O — callers decide when to
persist.

Directory layout (under the configured output root)::

    output/
    ├── episodes/
    │   ├── ep_001/
    │   │   ├── checkpoint_iter1.json
    │   │   ├── ...
    │   │   └── episode_summary.json
    │   ├── ep_002/
    │   │   └── ...
    │   └── ...
    ├── LESSONS.md          ← human-readable distilled lessons
    ├── lessons.json        ← machine-readable persistent lessons
    └── champion.json       ← current best kernel across all episodes
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Data shapes (documented, not enforced at runtime)
# ---------------------------------------------------------------------------

# PersistentLesson:
#   title: str            — one-line summary
#   strategy: str         — generalized optimization strategy
#   evidence: dict        — {episode, speedup, candidate_id, problem_family}
#   anti_pattern: bool    — True if this is a warning, not a recipe
#   suggested_focus: str  — where to steer the next episode
#   timestamp: float      — time.time() when recorded

# Champion:
#   code: str             — full kernel source
#   latency_ms: float     — best measured latency
#   episode_id: int       — episode that produced this champion
#   solution_path: str    — original file path (may be empty)
#   speedup_vs_baseline: float
#   history: list[dict]   — [{episode_id, latency_ms, timestamp}]


# ---------------------------------------------------------------------------
# Lesson persistence
# ---------------------------------------------------------------------------

def load_lessons(lessons_path: str | Path) -> list[dict[str, Any]]:
    """Load persistent lessons from a JSON file.

    Returns an empty list when the file does not exist (first episode).
    """
    path = Path(lessons_path)
    if not path.exists():
        return []
    try:
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return []
    except (json.JSONDecodeError, OSError):
        return []


def save_lessons(lessons: list[dict[str, Any]], lessons_path: str | Path) -> None:
    """Write persistent lessons to a JSON file (atomic via temp + rename)."""
    path = Path(lessons_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(lessons, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def append_lesson(
    lesson: dict[str, Any],
    lessons_path: str | Path,
    max_lessons: int = 50,
) -> list[dict[str, Any]]:
    """Load, append one lesson, trim to *max_lessons*, save, return updated list."""
    lessons = load_lessons(lessons_path)
    lesson.setdefault("timestamp", time.time())
    lessons.append(lesson)
    if len(lessons) > max_lessons:
        lessons = lessons[-max_lessons:]
    save_lessons(lessons, lessons_path)
    return lessons


def write_lessons_markdown(lessons: list[dict[str, Any]], md_path: str | Path) -> None:
    """Render persistent lessons as a human-readable Markdown file."""
    path = Path(md_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Persistent Optimization Lessons\n",
        f"_{len(lessons)} lessons recorded_\n",
    ]

    # Group: positive recipes first, anti-patterns second
    recipes = [l for l in lessons if not l.get("anti_pattern", False)]
    anti = [l for l in lessons if l.get("anti_pattern", False)]

    if recipes:
        lines.append("## Recipes (what helped)\n")
        for i, l in enumerate(recipes):
            title = l.get("title", f"Lesson {i + 1}")
            strategy = l.get("strategy", "")
            evidence = l.get("evidence", {})
            focus = l.get("suggested_focus", "")
            lines.append(f"### {title}\n")
            lines.append(f"- **Strategy:** {strategy}")
            lines.append(f"- **Evidence:** episode={evidence.get('episode', '?')}, "
                         f"speedup={evidence.get('speedup', '?')}")
            if focus:
                lines.append(f"- **Suggested focus:** {focus}")
            lines.append("")

    if anti:
        lines.append("## Anti-Patterns (what to avoid)\n")
        for i, l in enumerate(anti):
            title = l.get("title", f"Anti-pattern {i + 1}")
            strategy = l.get("strategy", "")
            evidence = l.get("evidence", {})
            lines.append(f"### ⚠ {title}\n")
            lines.append(f"- **Problem:** {strategy}")
            lines.append(f"- **Evidence:** episode={evidence.get('episode', '?')}, "
                         f"speedup={evidence.get('speedup', '?')}")
            lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# Champion persistence
# ---------------------------------------------------------------------------

def load_champion(champion_path: str | Path) -> dict[str, Any] | None:
    """Load the current champion kernel (or None on first episode)."""
    path = Path(champion_path)
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def save_champion(champion: dict[str, Any], champion_path: str | Path) -> None:
    """Persist the champion kernel (atomic write)."""
    path = Path(champion_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(champion, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def update_champion(
    candidate: dict[str, Any],
    episode_id: int,
    baseline_latency_ms: float,
    champion_path: str | Path,
) -> dict[str, Any]:
    """Decide whether *candidate* becomes the new champion.

    Rules (plan §6):
    - Accept only if correct (has latency) AND materially better (>1% faster).
    - Preserve previous champion when the episode yields no reliable win.
    - Record history for provenance.

    Returns the current champion dict (new or retained).
    """
    prev = load_champion(champion_path)

    new_lat = candidate.get("latency_ms")
    if new_lat is None:
        # Candidate is broken — keep previous champion
        return prev or _make_champion(candidate, episode_id, baseline_latency_ms)

    speedup = baseline_latency_ms / new_lat if new_lat > 0 else 0.0

    if prev is None:
        # First episode — always accept
        champ = _make_champion(candidate, episode_id, baseline_latency_ms, speedup)
        save_champion(champ, champion_path)
        return champ

    prev_lat = prev.get("latency_ms")
    if prev_lat is None or new_lat < prev_lat * 0.99:
        # Material improvement (>1%)
        history = prev.get("history", [])
        history.append({
            "episode_id": prev.get("episode_id"),
            "latency_ms": prev_lat,
            "timestamp": time.time(),
        })
        champ = _make_champion(candidate, episode_id, baseline_latency_ms, speedup)
        champ["history"] = history
        save_champion(champ, champion_path)
        return champ

    # No win — keep previous
    return prev


def _make_champion(
    candidate: dict[str, Any],
    episode_id: int,
    baseline_latency_ms: float,
    speedup: float | None = None,
) -> dict[str, Any]:
    """Build a champion record from a candidate dict."""
    lat = candidate.get("latency_ms")
    if speedup is None and lat and baseline_latency_ms:
        speedup = baseline_latency_ms / lat
    return {
        "code": candidate.get("code", ""),
        "latency_ms": lat,
        "episode_id": episode_id,
        "solution_path": candidate.get("solution_path", ""),
        "hw_metrics": candidate.get("hw_metrics"),
        "speedup_vs_baseline": speedup,
        "history": [],
        "timestamp": time.time(),
    }


# ---------------------------------------------------------------------------
# Episode artefacts
# ---------------------------------------------------------------------------

def init_episode_dir(output_root: str | Path, episode_id: int) -> Path:
    """Create and return the per-episode output directory (e.g. output/episodes/ep_001/)."""
    ep_dir = Path(output_root) / "episodes" / f"ep_{episode_id:03d}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    return ep_dir


def save_episode_summary(
    summary: dict[str, Any],
    episode_dir: str | Path,
) -> None:
    """Write episode_summary.json inside the episode directory."""
    path = Path(episode_dir) / "episode_summary.json"
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def load_episode_summaries(output_root: str | Path) -> list[dict[str, Any]]:
    """Load all past episode_summary.json files, sorted by episode_id."""
    episodes_root = Path(output_root) / "episodes"
    if not episodes_root.exists():
        return []
    summaries = []
    for ep_dir in sorted(episodes_root.iterdir()):
        summary_path = ep_dir / "episode_summary.json"
        if summary_path.exists():
            try:
                with open(summary_path) as f:
                    summaries.append(json.load(f))
            except (json.JSONDecodeError, OSError):
                pass
    return summaries


# ---------------------------------------------------------------------------
# Lesson distillation helpers
# ---------------------------------------------------------------------------

def distill_lessons_from_episode(
    episode_result: dict[str, Any],
    episode_id: int,
    episode_summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """Convert episode outcomes into persistent lesson records.

    This is a rule-based fallback; the primary distillation path is through the
    summarizer agent (which produces richer, LLM-distilled lessons).  Call this
    when you need a lightweight, zero-LLM distillation step.

    Parameters
    ----------
    episode_result:
        Return value of ``run_search_episode()`` (candidates, experiences, results, …).
    episode_id:
        Episode number.
    episode_summary:
        Pre-computed episode summary dict.

    Returns
    -------
    list of persistent-lesson dicts ready for ``append_lesson()``.
    """
    lessons: list[dict[str, Any]] = []

    speedup = episode_summary.get("speedup_vs_baseline", 1.0)
    best_lat = episode_summary.get("best_latency_ms")
    baseline_lat = episode_summary.get("baseline_latency_ms", best_lat)

    # Positive lesson from successful episodes
    if speedup is not None and speedup > 1.01 and best_lat is not None:
        candidates = episode_result.get("candidates", [])
        best_code = ""
        for c in candidates:
            if c.get("latency_ms") == best_lat:
                best_code = c.get("code", "")[:500]
                break

        lessons.append({
            "title": f"Episode {episode_id}: {speedup:.2f}x speedup achieved",
            "strategy": f"Search episode {episode_id} produced a kernel with "
                        f"latency {best_lat:.4f} ms (baseline {baseline_lat:.4f} ms). "
                        f"See episode checkpoints for detailed iteration history.",
            "evidence": {
                "episode": episode_id,
                "speedup": round(speedup, 4),
                "latency_ms": best_lat,
                "baseline_latency_ms": baseline_lat,
            },
            "anti_pattern": False,
            "suggested_focus": "Continue exploring similar tiling / fusion directions.",
            "timestamp": time.time(),
        })

    # Anti-pattern from regressions or empty episodes
    failures = episode_summary.get("num_failures", 0)
    total = episode_summary.get("num_candidates", 0)
    if total > 0 and failures / total > 0.8:
        lessons.append({
            "title": f"Episode {episode_id}: high failure rate ({failures}/{total})",
            "strategy": f"Over 80% of executor attempts in episode {episode_id} failed. "
                        f"Consider broader exploration, smaller changes, or structural "
                        f"rewrites instead of micro-tuning.",
            "evidence": {
                "episode": episode_id,
                "failure_rate": round(failures / total, 2),
            },
            "anti_pattern": True,
            "suggested_focus": "Broader exploration / structural rewrites",
            "timestamp": time.time(),
        })

    if speedup is not None and speedup < 0.99:
        lessons.append({
            "title": f"Episode {episode_id}: regression detected ({speedup:.2f}x)",
            "strategy": f"Episode produced kernels slower than baseline. "
                        f"Anti-pattern: the optimization directions explored were harmful.",
            "evidence": {"episode": episode_id, "speedup": round(speedup, 4)},
            "anti_pattern": True,
            "suggested_focus": "Revisit planner prompts / avoid similar directions",
            "timestamp": time.time(),
        })

    return lessons


# ---------------------------------------------------------------------------
# Plateau / stuck detection
# ---------------------------------------------------------------------------

def detect_plateau(
    output_root: str | Path,
    window: int = 3,
    marginal_threshold: float = 1.01,
    high_failure_rate: float = 0.7,
) -> dict[str, Any]:
    """Analyse recent episode summaries to decide whether optimisation is stuck.

    Signals (plan §7):
    1. **Marginal improvement** — last *window* episodes all show < *marginal_threshold*×
       speedup over their own baselines.
    2. **Repeated high failure rate** — last *window* episodes all have > *high_failure_rate*
       executor failures.
    3. **Plateau vs champion** — champion latency hasn't moved materially across
       the last *window* episodes.

    Returns a dict:
        is_stuck: bool
        reason: str                  — human-readable explanation
        recommended_action: str      — what to change for the next episode
        config_overrides: dict       — suggested config tweaks (may be empty)
    """
    summaries = load_episode_summaries(output_root)
    if len(summaries) < window:
        return {
            "is_stuck": False,
            "reason": f"Only {len(summaries)} episodes recorded (need {window})",
            "recommended_action": "Continue normal exploration",
            "config_overrides": {},
        }

    recent = summaries[-window:]

    # Signal 1: marginal improvement
    speedups = [s.get("speedup_vs_baseline", 1.0) for s in recent]
    all_marginal = all(
        sp is not None and sp < marginal_threshold for sp in speedups
    )

    # Signal 2: repeated high failure rate
    failure_rates = []
    for s in recent:
        total = s.get("num_candidates", 0)
        fails = s.get("num_failures", 0)
        failure_rates.append(fails / total if total > 0 else 0.0)
    all_high_failures = all(fr > high_failure_rate for fr in failure_rates)

    # Signal 3: champion plateau (champion latency stagnant)
    latencies = [s.get("best_latency_ms") for s in recent]
    latencies = [l for l in latencies if l is not None]
    champion_plateau = False
    if len(latencies) >= 2:
        best_recent = min(latencies)
        best_older = summaries[-window - 1].get("best_latency_ms") if len(summaries) > window else None
        if best_older and best_recent and best_recent > 0:
            champion_plateau = (best_older / best_recent) < marginal_threshold

    # Decision logic
    if all_marginal and all_high_failures:
        return {
            "is_stuck": True,
            "reason": (
                f"Last {window} episodes all show marginal speedup (<{marginal_threshold}×) "
                f"AND high failure rate (>{high_failure_rate:.0%}). "
                "The planner may be proposing changes the executor cannot implement."
            ),
            "recommended_action": (
                "Shift to broader exploration: increase breadth, reduce per-episode iters "
                "for more frequent lesson distillation, and inject anti-pattern warnings "
                "into the planner prompt."
            ),
            "config_overrides": {
                "suggest_broader_breadth": True,
                "suggest_smaller_iters": True,
                "inject_anti_patterns": True,
            },
        }
    elif all_marginal:
        return {
            "is_stuck": True,
            "reason": (
                f"Last {window} episodes all show marginal improvement "
                f"(speedup < {marginal_threshold}×). Search may be in a local optimum."
            ),
            "recommended_action": (
                "Encourage structural rewrites over micro-tuning. "
                "Consider changing the problem formulation or trying entirely different "
                "tiling strategies."
            ),
            "config_overrides": {
                "planner_emphasis": "structural_rewrites",
                "suggest_smaller_iters": True,
            },
        }
    elif all_high_failures:
        return {
            "is_stuck": True,
            "reason": (
                f"Last {window} episodes all have >{high_failure_rate:.0%} executor "
                "failure rate. The LLM may be generating unrealistic optimization plans."
            ),
            "recommended_action": (
                "Tighten planner constraints: ask for smaller, incremental changes. "
                "Reduce per-episode iters so failed attempts don't waste budget."
            ),
            "config_overrides": {
                "planner_emphasis": "incremental_only",
                "suggest_smaller_iters": True,
            },
        }
    elif champion_plateau:
        return {
            "is_stuck": True,
            "reason": (
                f"Champion latency has not improved materially across the last "
                f"{window}+ episodes."
            ),
            "recommended_action": (
                "The current search direction is exhausted. Switch to a fresh "
                "starting point or radically different config (e.g., different "
                "breadth, more samples, different temperature)."
            ),
            "config_overrides": {
                "suggest_broader_breadth": True,
                "suggest_higher_temperature": True,
            },
        }

    return {
        "is_stuck": False,
        "reason": "Recent episodes show healthy improvement",
        "recommended_action": "Continue normal exploration",
        "config_overrides": {},
    }
