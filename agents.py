"""Planner, Executor, Summarizer LLM agents.

Each agent reads .txt prompts, renders {var} templates, calls the LLM,
and returns structured results. Prompt paths and model config come from
the config dict — nothing is hardcoded.
"""

import re
import json
import asyncio
import uuid
import traceback
from pathlib import Path

from openai import AsyncOpenAI

from triton_backend import Problem, ProfileResult, profile as triton_profile
from hardware_profiler import create_profiler, HardwareProfiler, summarize_profile_metrics

# Module-level profiler cache (lazily created once per process)
_profiler: HardwareProfiler | None = None


def _get_profiler(config: dict) -> HardwareProfiler:
    global _profiler
    if _profiler is None:
        _profiler = create_profiler(config)
    return _profiler


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _render(template: str, **kwargs) -> str:
    """Replace {var} placeholders in template with kwargs values."""
    result = template
    for key, value in kwargs.items():
        result = result.replace("{" + key + "}", str(value))
    return result


def _extract_code(text: str) -> str | None:
    """Extract first ```python ... ``` code block from LLM output."""
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

async def _chat(
    client: AsyncOpenAI,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.7,
    max_tokens: int = 20000,
    timeout: float = 600,
) -> str | None:
    """Single async chat completion with retries."""
    for attempt in range(5):
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            return resp.choices[0].message.content
        except Exception as e:
            if attempt == 4:
                print(f"[LLM] Failed after 5 retries: {e}")
                return None
            await asyncio.sleep(2 ** attempt)


async def _gather_llm(client, model, system, user, n: int, temperature: float = 0.7) -> list[str]:
    """Fire N parallel LLM calls, return non-None responses."""
    tasks = [_chat(client, model, system, user, temperature) for _ in range(n)]
    results = await asyncio.gather(*tasks)
    return [r for r in results if r is not None]


def _format_hw_profile(latency: float | None, hw_metrics: dict | None) -> str:
    """Format latency + optional hardware metrics for planner/summarizer prompts."""
    summary = summarize_profile_metrics(hw_metrics)
    if not hw_metrics:
        return f"latency: {latency} ms" if latency is not None else "latency: unknown"

    lines = [f"latency: {latency} ms" if latency is not None else "latency: unknown"]
    if summary:
        lines.extend([
            "",
            "=== Bottleneck Summary ===",
            f"  bottleneck: {summary.get('bottleneck', 'unknown')}",
            f"  confidence: {summary.get('confidence', 'unknown')}",
        ])
        for item in summary.get("evidence", []):
            lines.append(f"  evidence: {item}")
        for item in summary.get("suggested_actions", []):
            lines.append(f"  suggested_action: {item}")

    lines.extend(["", "=== Hardware Metrics ==="])
    rendered_keys: set[str] = set()
    preferred_order = [
        "compute_util_pct", "memory_bw_util_pct",
        "occupancy_pct", "tensor_core_util_pct",
        "l1_hit_rate_pct", "l2_hit_rate_pct",
        "stall_memory_pct", "stall_sync_pct", "stall_other_pct",
        "registers_per_thread",
    ]

    for key in preferred_order:
        val = hw_metrics.get(key)
        if val is None:
            continue
        rendered_keys.add(key)
        lines.append(f"  {key}: {val:.1f}" if isinstance(val, float) else f"  {key}: {val}")

    for key, val in hw_metrics.items():
        if key in rendered_keys or key.startswith("_"):
            continue
        lines.append(f"  {key}: {val:.1f}" if isinstance(val, float) else f"  {key}: {val}")

    lines.append("========================")
    return "\n".join(lines)


def _build_planner_system(config: dict, persistent_lessons: list[dict] | None = None) -> str:
    path = Path(config["prompt_dir"]) / "planner_system.txt"
    template = _read(str(path))

    # Build the {past_experiences_section} block.
    # Episode-local experiences are injected separately by the planner() caller
    # (appended to the system prompt at call time, below).  Persistent
    # cross-episode lessons go into this placeholder so they appear before the
    # Triton reference material.
    section = ""
    if persistent_lessons:
        recipes = [l for l in persistent_lessons if not l.get("anti_pattern", False)]
        anti = [l for l in persistent_lessons if l.get("anti_pattern", False)]
        parts = []
        if recipes:
            parts.append("## Cross-Episode Optimization Recipes (proven strategies)\n")
            for l in recipes[-8:]:  # Most recent 8 recipes
                parts.append(f"- **{l.get('title', 'Recipe')}**: {l.get('strategy', '')}")
                focus = l.get("suggested_focus", "")
                if focus:
                    parts.append(f"  → Suggested focus: {focus}")
            parts.append("")
        if anti:
            parts.append("## Cross-Episode Anti-Patterns (avoid these)\n")
            for l in anti[-5:]:  # Most recent 5 anti-patterns
                parts.append(f"- ⚠ **{l.get('title', 'Anti-pattern')}**: {l.get('strategy', '')}")
            parts.append("")
        section = "\n".join(parts)

    return _render(template, past_experiences_section=section)


def _build_planner_user(kernel_code: str, problem_str: str, profile_str: str, config: dict) -> str:
    path = Path(config["prompt_dir"]) / "planner_user.txt"
    template = _read(str(path))
    return _render(
        template,
        definition_str=problem_str,
        kernel_code=kernel_code,
        profile=profile_str,
    )


def _format_problem(problem: Problem) -> str:
    """Format Problem as human-readable string for LLM prompts."""
    lines = [f"Name: {problem.name}"]
    lines.append("\nInputs:")
    for inp in problem.inputs:
        shape_str = "scalar" if inp["shape"] is None else f"[{', '.join(map(str, inp['shape']))}]"
        lines.append(f"  {inp['name']}: {shape_str} ({inp['dtype']})")
    lines.append("\nOutputs:")
    for out in problem.outputs:
        shape_str = "scalar" if out["shape"] is None else f"[{', '.join(map(str, out['shape']))}]"
        lines.append(f"  {out['name']}: {shape_str} ({out['dtype']})")
    lines.append(f"\nReference Implementation:\n{problem.reference}")
    return "\n".join(lines)


async def planner(
    candidates: list[dict],
    experiences: list[dict],
    problem: Problem,
    config: dict,
    persistent_lessons: list[dict] | None = None,
) -> list[dict]:
    """Generate BREADTH optimization plans per candidate kernel.

    Parameters
    ----------
    persistent_lessons:
        Cross-episode distilled lessons (recipes + anti-patterns).  Injected
        into the system prompt **before** the Triton reference material so the
        planner sees strategic guidance first.  Distinct from *experiences*
        which are episode-local and appended at the end.
    """
    model_cfg = config.get("model_backend", config["model"])
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])
    system = _build_planner_system(config, persistent_lessons=persistent_lessons)

    # Inject episode-local experiences into system prompt (after persistent lessons)
    if experiences:
        exp_lines = ["\n# This Episode's Optimization Experiences\n"]
        for i, exp in enumerate(experiences):
            exp_lines.append(f"\n## Experience {i + 1}")
            exp_lines.append(exp.get("summary", json.dumps(exp)))
        system += "\n".join(exp_lines)

    problem_str = _format_problem(problem)
    breadth = config.get("breadth", 4)

    all_plans = []
    for ci, candidate in enumerate(candidates):
        code = candidate.get("code", "")
        latency = candidate.get("latency_ms", "unknown")
        hw_metrics = candidate.get("hw_metrics")
        profile_str = _format_hw_profile(latency, hw_metrics)

        user = _build_planner_user(code, problem_str, profile_str, config)
        responses = await _gather_llm(
            client, model_cfg["model"], system, user,
            n=breadth, temperature=0.7,
        )

        for ri, resp in enumerate(responses):
            if resp:
                all_plans.append({
                    "baseline_code": code,
                    "plan": resp,
                    "plan_id": f"plan_{ci}_{ri}",
                    "branch_id": str(ci),
                })

    return all_plans


# ---------------------------------------------------------------------------
# Executor agent
# ---------------------------------------------------------------------------

def _build_executor_system(config: dict) -> str:
    prompt_dir = Path(config["prompt_dir"])
    system = _read(str(prompt_dir / "executor_system.txt"))

    # Expand {triton_api_ref} if present
    if "{triton_api_ref}" in system:
        ref_path = prompt_dir / "triton_api_reference.md"
        if ref_path.exists():
            system = system.replace("{triton_api_ref}", _read(str(ref_path)))
    return system


def _build_executor_user(problem_str: str, kernel_code: str, plan: str, config: dict) -> str:
    path = Path(config["prompt_dir"]) / "executor_user.txt"
    template = _read(str(path))
    return _render(
        template,
        problem_code=problem_str,
        kernel_code=kernel_code,
        optimization_plan=plan,
    )


async def executor(
    plans: list[dict],
    problem: Problem,
    candidates: list[dict],
    config: dict,
) -> list[dict]:
    """Implement each plan as Triton code, then compile + benchmark.

    Returns list of {baseline_code, plan_id, branch_id, code, compiled,
    correct, latency_ms, speedup, error, ...}.
    """
    model_cfg = config.get("model_backend", config["model"])
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])
    system = _build_executor_system(config)
    problem_str = _format_problem(problem)
    num_samples = config.get("num_samples", 2)

    # Build baseline latency map for speedup calculation
    baseline_latency_map = {}
    for c in candidates:
        if c.get("latency_ms"):
            baseline_latency_map[c["code"]] = c["latency_ms"]

    # Try importing generator (uses multi-worker + refinement)
    try:
        from generator import generate_kernel as gen_kernel
        _has_generator = True
    except ImportError:
        _has_generator = False

    results = []
    for plan_item in plans:
        baseline_code = plan_item["baseline_code"]
        plan_text = plan_item["plan"]
        plan_id = plan_item["plan_id"]
        branch_id = plan_item["branch_id"]

        # Use Generator (multi-worker + refinement) for higher correctness
        if _has_generator:
            for si in range(num_samples):
                kernel = await gen_kernel(
                    problem, baseline_code, plan_text, config,
                )
                if kernel is not None:
                    lat = kernel.get("latency_ms")
                    results.append({
                        "baseline_code": baseline_code,
                        "plan_id": plan_id,
                        "branch_id": branch_id,
                        "sample_id": str(si),
                        "code": kernel["code"],
                        "compiled": True,
                        "correct": True,
                        "runnable": True,
                        "latency_ms": lat,
                    })
                    bl = baseline_latency_map.get(baseline_code)
                    if bl and lat:
                        results[-1]["speedup"] = bl / lat

                    # NCU profiling for successful kernels
                    if lat is not None:
                        profiler = _get_profiler(config)
                        hw = profiler.profile(kernel["code"], problem, config)
                        if hw:
                            results[-1]["hw_metrics"] = hw
                else:
                    results.append({
                        "baseline_code": baseline_code,
                        "plan_id": plan_id,
                        "branch_id": branch_id,
                        "sample_id": str(si),
                        "error": "Generator: all workers failed",
                    })
        else:
            # Fallback: direct LLM + profile
            user = _build_executor_user(problem_str, baseline_code, plan_text, config)
            responses = await _gather_llm(
                client, model_cfg["model"], system, user,
                n=num_samples, temperature=0.3,
            )

            for si, resp in enumerate(responses):
                code = _extract_code(resp)
                if code is None:
                    if resp and ("import triton" in resp or "def run" in resp or "@triton" in resp):
                        code = resp
                    else:
                        results.append({
                            "baseline_code": baseline_code,
                            "plan_id": plan_id,
                            "branch_id": branch_id,
                            "sample_id": str(si),
                            "code": resp,
                            "error": "No code block found in LLM response",
                        })
                        continue

                timeout = config.get("timeout_seconds", 300)
                pr = triton_profile(code, problem, timeout_seconds=timeout)

                entry: dict = {
                    "baseline_code": baseline_code,
                    "plan_id": plan_id,
                    "branch_id": branch_id,
                    "sample_id": str(si),
                    "code": code,
                    "compiled": pr.compiled,
                    "correct": pr.correct,
                    "runnable": pr.runnable,
                }

                if pr.error:
                    entry["error"] = pr.error
                    import os as _os
                    dbg_dir = "output/_debug"
                    _os.makedirs(dbg_dir, exist_ok=True)
                    dbg_path = _os.path.join(dbg_dir, f"{plan_id}_s{si}.py")
                    with open(dbg_path, "w") as _f:
                        _f.write(f"# Error: {pr.error}\n\n{code}")
                    entry["debug_path"] = dbg_path

                if pr.latency_ms is not None:
                    entry["latency_ms"] = pr.latency_ms
                    bl = baseline_latency_map.get(baseline_code)
                    if bl:
                        entry["speedup"] = bl / pr.latency_ms

                # NCU profiling for successful kernels
                if pr.compiled and pr.correct and pr.latency_ms is not None:
                    profiler = _get_profiler(config)
                    hw = profiler.profile(code, problem, config)
                    if hw:
                        entry["hw_metrics"] = hw

                results.append(entry)

    return results


# ---------------------------------------------------------------------------
# Summarizer agent
# ---------------------------------------------------------------------------

def _build_summarizer_system(config: dict, persistent_lessons: list[dict] | None = None) -> str:
    path = Path(config["prompt_dir"]) / "summarizer_system.txt"
    template = _read(str(path))

    # Build {past_lessons_context} — gives the summarizer awareness of what
    # has already been learned so it can emit novel / refined lessons.
    context = ""
    if persistent_lessons:
        recipes = [l for l in persistent_lessons if not l.get("anti_pattern", False)]
        anti = [l for l in persistent_lessons if l.get("anti_pattern", False)]
        parts = ["\n# Past Cross-Episode Lessons (already known)\n"]
        if recipes:
            parts.append("## Previously identified recipes:")
            for l in recipes[-5:]:
                parts.append(f"- {l.get('title', '')}: {l.get('strategy', '')[:200]}")
            parts.append("")
        if anti:
            parts.append("## Previously identified anti-patterns:")
            for l in anti[-5:]:
                parts.append(f"- ⚠ {l.get('title', '')}: {l.get('strategy', '')[:200]}")
            parts.append("")
        parts.append("Avoid re-discovering the same lessons. Focus on **new, distinct** insights.\n")
        context = "\n".join(parts)

    return _render(template, past_lessons_context=context)


def _build_summarizer_user(
    slow_kernel: str,
    fast_kernel: str,
    speedup: float,
    slow_profile: str,
    fast_profile: str,
    config: dict,
) -> str:
    path = Path(config["prompt_dir"]) / "summarizer_user.txt"
    template = _read(str(path))
    return _render(
        template,
        slow_kernel=slow_kernel,
        fast_kernel=fast_kernel,
        speedup=f"{speedup:.4f}x",
        slow_profile=slow_profile,
        fast_profile=fast_profile,
    )


async def summarizer(
    executor_results: list[dict],
    candidates: list[dict],
    config: dict,
    persistent_lessons: list[dict] | None = None,
) -> list[dict]:
    """Extract optimization experiences from slow-fast kernel pairs.

    Uses the same threshold-based filtering as the original AccelOpt:
    positive plans (speedup > max_threshold) and negative (speedup < 1/min_threshold).

    Parameters
    ----------
    persistent_lessons:
        Cross-episode lessons already recorded.  Injected into the system prompt
        so the summarizer avoids re-discovering identical insights and produces
        novel, more refined lessons instead.
    """
    from search import filter_experiences

    model_cfg = config.get("model_backend", config["model"])
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])
    system = _build_summarizer_system(config, persistent_lessons=persistent_lessons)

    positive, negative = filter_experiences(
        executor_results,
        max_threshold=config.get("max_threshold", 1.04),
        min_threshold=config.get("min_threshold", 1.15),
    )

    topk = config.get("topk", 8)
    half = topk // 2
    selected = positive[:half] + negative[:half]

    experiences = []
    baseline_profiles = {
        c.get("code", ""): _format_hw_profile(c.get("latency_ms"), c.get("hw_metrics"))
        for c in candidates
    }
    baseline_latencies = {
        c.get("code", ""): c.get("latency_ms")
        for c in candidates
    }
    baseline_hw_metrics = {
        c.get("code", ""): c.get("hw_metrics")
        for c in candidates
    }
    for item in selected:
        # Construct slow-fast pair
        baseline_code = item.get("baseline_code", candidates[0].get("code", ""))
        baseline_latency = baseline_latencies.get(baseline_code)
        baseline_hw = baseline_hw_metrics.get(baseline_code)

        slow_code = baseline_code
        fast_code = item.get("code", "")
        slow_profile = baseline_profiles.get(baseline_code, _format_hw_profile(baseline_latency, baseline_hw))
        fast_profile = _format_hw_profile(item.get("latency_ms"), item.get("hw_metrics"))
        speedup = item.get("speedup", 1.0)

        if speedup < 1.0:
            slow_code, fast_code = fast_code, slow_code
            slow_profile, fast_profile = fast_profile, slow_profile

        user = _build_summarizer_user(
            slow_code,
            fast_code,
            max(speedup, 1.0 / speedup) if speedup not in (0, None) else 0,
            slow_profile,
            fast_profile,
            config,
        )
        resp = await _chat(client, model_cfg["model"], system, user, temperature=0.7)

        if resp:
            title = ""
            m = re.search(r'\*\*(.*?)\*\*', resp)
            if m:
                title = m.group(0)

            experiences.append({
                "speedup": max(speedup, 1.0 / speedup) if speedup != 0 else 0,
                "summary": resp,
                "title": title,
            })

    return experiences
