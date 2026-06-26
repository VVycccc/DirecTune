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

from triton_backend import Problem, ProfileResult, profile as triton_profile, anti_pytorch_check, adaptive_rel_tol, record_usage
from hardware_profiler import create_profiler, HardwareProfiler, summarize_profile_metrics
from fix_code_gen import parse_modifications, DiffApplier, truncate_error_log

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
            record_usage(resp)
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


def _build_lessons_section(persistent_lessons: list[dict] | None) -> str:
    """Build the {past_experiences_section} block from persistent lessons.

    Shared by planner (classic) and unified_editor (v5). Episode-local
    experiences are injected separately by the caller (appended to the
    system prompt at call time), so this covers only cross-episode lessons.
    """
    if not persistent_lessons:
        return ""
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
    return "\n".join(parts)


def _build_planner_system(config: dict, persistent_lessons: list[dict] | None = None) -> str:
    path = Path(config["prompt_dir"]) / "planner_system.txt"
    template = _read(str(path))
    section = _build_lessons_section(persistent_lessons)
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


def _load_skill_context(config: dict) -> str:
    """Load AKG Triton skill knowledge for executor prompts.

    Reads .md skill files from the AKG vendored triton-cuda skill directory.
    """
    skill_dir = config.get("skill_dir", "")
    if not skill_dir:
        # Default: use AKG vendored skills if available
        default = Path(__file__).resolve().parent / "akg_frontend" / "akg_agents" / "op" / "resources" / "skills" / "triton-cuda"
        if default.exists():
            skill_dir = str(default)
        else:
            return ""

    skill_path = Path(skill_dir)
    if not skill_path.exists():
        return ""

    parts = []
    for sub in ["guides", "evolved"]:
        sub_path = skill_path / sub
        if not sub_path.is_dir():
            continue
        for md_file in sorted(sub_path.glob("**/SKILL.md")):
            try:
                text = md_file.read_text()
                if len(text) > 8000:
                    text = text[:8000] + "\n...(truncated)\n"
                parts.append(f"## {md_file.parent.name}\n{text}")
            except Exception:
                pass

    if parts:
        return "\n\n".join(parts)
    return ""


# ---------------------------------------------------------------------------
# Dynamic skill retrieval (v5) — replaces static _load_skill_context for the
# unified editor. Selects only skills relevant to the current operator type
# via AKG's OperatorSkillCatalog, instead of dumping all 72KB.
# ---------------------------------------------------------------------------

# Problem JSON op_type vocabulary -> skill metadata operator_type vocabulary.
# Problems use "gemm"/"reduction"; skill operator_patterns use "matmul"/"reduce".
_OP_TYPE_TO_SKILL = {
    "gemm": "matmul",
    "reduction": "reduce",
}


def _derive_op_type(problem: Problem, config: dict) -> str:
    """Derive the operator_type used for skill filtering.

    The Problem dataclass drops op_type from the JSON (triton_backend.load_problem),
    and optimize_loop._get_op_type() returns None via getattr(problem, "op_type").
    So we re-read the problem JSON file for the true op_type, then map vocab.
    Skills with operator_patterns="all" match any type (handled by the matcher).
    """
    # 1. Explicit override in config takes priority.
    ot = config.get("op_type")
    if ot:
        return _OP_TYPE_TO_SKILL.get(ot, ot)
    # 2. Re-read the problem JSON file.
    problem_path = config.get("problem")
    if problem_path:
        try:
            with open(problem_path) as f:
                data = json.load(f)
            raw = data.get("op_type", "")
            if raw:
                return _OP_TYPE_TO_SKILL.get(raw, raw)
        except Exception:
            pass
    return ""


def _load_skill_context_dynamic(config: dict, problem: Problem) -> str:
    """Dynamically retrieve AKG skills filtered by operator type.

    Replaces the static 72KB full-load (_load_skill_context). Uses
    OperatorSkillCatalog.filter_by_context to keep only skills relevant to
    the current op_type (plus "all"-tagged general skills). Falls back to
    the static full load on any failure so the editor always has *some*
    skill context.
    """
    try:
        import sys as _sys
        akg_root = str(Path(__file__).resolve().parent / "akg_frontend")
        if akg_root not in _sys.path:
            _sys.path.insert(0, akg_root)
        from akg_agents.op.skill.operator_skill_catalog import OperatorSkillCatalog

        catalog = OperatorSkillCatalog()
        op_type = _derive_op_type(problem, config)
        skills = catalog.filter_by_context(
            dsl="triton_cuda",
            backend="cuda",
            framework="torch",
            hardware="a100",
            operator_type=op_type,
        )
        if skills:
            rendered = OperatorSkillCatalog.render_as_markdown(skills)
            names = [getattr(s, "name", "?") for s in skills]
            print(f"  [dynamic-skill] op_type={op_type!r} -> {len(skills)} skills: {names}")
            return rendered
        print(f"  [dynamic-skill] no skills matched op_type={op_type!r}, falling back to static load")
    except Exception as e:
        print(f"  [dynamic-skill] catalog failed: {e!r}, falling back to static load")
    return _load_skill_context(config)


async def executor(
    plans: list[dict],
    problem: Problem,
    candidates: list[dict],
    config: dict,
) -> list[dict]:
    """Implement each plan by directly editing the kernel code.

    The LLM receives the current kernel + the planner's optimization plan,
    and outputs a modified version.  Failed attempts are retried with error
    feedback (max 3 retries per plan).  Successful kernels get NCU profiled.
    """
    model_cfg = config.get("model_backend", config["model"])
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])
    system = _build_executor_system(config)

    # Inject Triton skill context
    skill_ctx = _load_skill_context(config)
    if skill_ctx:
        system = skill_ctx + "\n\n---\n\n" + system

    problem_str = _format_problem(problem)
    num_samples = config.get("num_samples", 1)
    max_retries = config.get("executor_max_retries", 3)

    baseline_latency_map = {}
    for c in candidates:
        if c.get("latency_ms"):
            baseline_latency_map[c["code"]] = c["latency_ms"]

    results = []
    for plan_item in plans:
        baseline_code = plan_item["baseline_code"]
        plan_text = plan_item["plan"]
        plan_id = plan_item["plan_id"]
        branch_id = plan_item["branch_id"]

        for si in range(num_samples):
            code = None
            last_error = ""
            last_code = None
            for retry in range(max_retries + 1):
                user = _build_executor_user(problem_str, baseline_code, plan_text, config)
                if retry > 0 and last_code is not None and last_error:
                    user += f"\n\n# 上次修改失败，请修正\n## 失败的代码\n```python\n{last_code[:3000]}\n```\n## 错误信息\n{last_error[:2000]}"

                resp = await _chat(client, model_cfg["model"], system, user, temperature=0.3 if retry > 0 else 0.7)
                if resp is None:
                    last_error = "LLM call failed"
                    continue

                new_code = _extract_code(resp)
                last_code = new_code
                if new_code is None:
                    if resp and ("import triton" in resp or "def run" in resp or "@triton" in resp):
                        new_code = resp
                    else:
                        last_error = "No code block found in LLM response"
                        continue

                timeout = config.get("timeout_seconds", 300)
                pr = triton_profile(new_code, problem, timeout_seconds=timeout)

                if pr.compiled and pr.correct:
                    code = new_code
                    break

                last_error = pr.error or "Verification failed"
                if not pr.compiled:
                    last_error = f"[compile] {pr.error}"
                elif not pr.correct:
                    last_error = f"[validation] {pr.error}"

            if code is None:
                # Save last failed attempt for debugging
                if last_code:
                    import os as _os2
                    dbg_dir = "output/_debug"; _os2.makedirs(dbg_dir, exist_ok=True)
                    with open(f"{dbg_dir}/{plan_id}_s{si}.py", "w") as _f:
                        _f.write(f"# Error: {last_error}\n\n{last_code}")
                results.append({
                    "baseline_code": baseline_code, "plan_id": plan_id,
                    "branch_id": branch_id, "sample_id": str(si),
                    "error": f"All {max_retries} retries exhausted: {last_error}" if last_error else "No code produced",
                })
                continue

            pr = triton_profile(code, problem, timeout_seconds=config.get("timeout_seconds", 300))

            entry: dict = {
                "baseline_code": baseline_code, "plan_id": plan_id,
                "branch_id": branch_id, "sample_id": str(si),
                "code": code,
                "compiled": pr.compiled, "correct": pr.correct, "runnable": pr.runnable,
            }
            if pr.error:
                entry["error"] = pr.error
            if pr.latency_ms is not None:
                entry["latency_ms"] = pr.latency_ms
                bl = baseline_latency_map.get(baseline_code)
                if bl:
                    entry["speedup"] = bl / pr.latency_ms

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


# ---------------------------------------------------------------------------
# Unified editing agent (v5) — merges planner + executor into a single agent
# that analyzes the bottleneck and emits an incremental search/replace patch
# in one inference. Falls back to full rewrite only when the patch fails to
# apply or verification keeps failing. Replaces the 3-role beam search.
# ---------------------------------------------------------------------------

def _verify_code(code: str, problem: Problem, timeout: int) -> tuple[ProfileResult | None, str | None]:
    """Anti-PyTorch pre-check + compile/correctness/benchmark verification.

    Returns (ProfileResult, None) on success, or (None, error_str) on failure.
    Centralizes the verification so the incremental and full-rewrite paths
    share identical checks.
    """
    ap_err = anti_pytorch_check(code)
    if ap_err:
        return None, f"[anti-pytorch] {ap_err}"
    pr = triton_profile(code, problem, timeout_seconds=timeout, rel_tol=adaptive_rel_tol(problem))
    if pr.compiled and pr.correct:
        return pr, None
    if not pr.compiled:
        return None, f"[compile] {pr.error}"
    if not pr.correct:
        return None, f"[validation] {pr.error}"
    return None, pr.error or "verification failed"


def _build_unified_system(
    config: dict, problem: Problem, persistent_lessons: list[dict] | None = None,
) -> str:
    """System prompt for the unified editor: dynamic skill + lessons + triton ref."""
    prompt_dir = Path(config["prompt_dir"])
    template = _read(str(prompt_dir / "unified_editor_system.txt"))
    section = _build_lessons_section(persistent_lessons)
    skill_ctx = _load_skill_context_dynamic(config, problem)
    triton_ref = ""
    ref_path = prompt_dir / "triton_api_reference.md"
    if ref_path.exists():
        triton_ref = _read(str(ref_path))
    return _render(
        template,
        triton_api_ref=triton_ref,
        skill_context=skill_ctx,
        past_experiences_section=section,
    )


def _build_unified_user(
    kernel_code: str, problem_str: str, profile_str: str, config: dict,
    direction_directive: str = "",
) -> str:
    path = Path(config["prompt_dir"]) / "unified_editor_user.txt"
    template = _read(str(path))
    return _render(
        template,
        definition_str=problem_str,
        kernel_code=kernel_code,
        profile=profile_str,
        direction_directive=direction_directive,
    )


def _parse_unified_response(resp: str | None) -> tuple[list, str]:
    """Parse the unified editor's JSON into (modifications, change_description).

    Reuses fix_code_gen.parse_modifications for the modifications list, and
    separately extracts change_description/summary for experience seeding.
    """
    mods = parse_modifications(resp) if resp else []
    change_desc = ""
    if resp:
        try:
            m = re.search(r"\{.*\}", resp, re.DOTALL)
            if m:
                data = json.loads(m.group(0))
                change_desc = data.get("change_description") or data.get("summary") or ""
        except Exception:
            pass
    return mods, change_desc


def _build_unified_result(
    baseline_code: str, plan_id: str, branch_id: str, code: str, pr: ProfileResult,
    change_desc: str, edit_mode: str, match_levels: dict,
    baseline_latency_map: dict, config: dict, problem: Problem,
) -> dict:
    """Build a success result entry (executor-result-compatible shape)."""
    entry: dict = {
        "baseline_code": baseline_code,
        "plan_id": plan_id,
        "branch_id": branch_id,
        "sample_id": "0",
        "code": code,
        "compiled": pr.compiled,
        "correct": pr.correct,
        "runnable": pr.runnable,
        "change_description": change_desc,
        "edit_mode": edit_mode,
        "match_levels": match_levels,
    }
    if pr.error:
        entry["error"] = pr.error
    if pr.latency_ms is not None:
        entry["latency_ms"] = pr.latency_ms
        bl = baseline_latency_map.get(baseline_code)
        if bl:
            entry["speedup"] = bl / pr.latency_ms
    if pr.compiled and pr.correct and pr.latency_ms is not None:
        try:
            profiler = _get_profiler(config)
            hw = profiler.profile(code, problem, config)
            if hw:
                entry["hw_metrics"] = hw
        except Exception as e:
            print(f"  [unified] NCU profile failed: {e!r}")
    return entry


async def _unified_edit_one(
    ci: int, ri: int, resp: str | None, baseline_code: str,
    problem: Problem, config: dict, client: AsyncOpenAI, model: str,
    baseline_latency_map: dict, problem_str: str, full_rewrite_system: str,
    branch_id: str | None = None,
) -> dict:
    """Process one sampled patch: try incremental, fall back to full rewrite.

    `resp` is the already-sampled incremental LLM response. `full_rewrite_system`
    is the executor system prompt (with dynamic skill prepended) reused across
    full-rewrite retries. `branch_id` carries the optimization-direction label
    in direction-organized mode (e.g. ``dir_5_algo``); when None it falls back
    to ``str(ci)`` (the legacy parent-index label).
    """
    plan_id = f"ue_{ci}_{ri}"
    bid = branch_id if branch_id is not None else str(ci)
    # In direction mode bid is a direction label (e.g. "dir_5_algo_equiv");
    # in legacy mode it equals str(ci) and duplicates the ue_{ci}_ prefix, so
    # only tag the log when it carries new info.
    tag = f" [{bid}]" if bid != str(ci) else ""
    timeout = config.get("timeout_seconds", 300)
    max_full = config.get("unified_fail_threshold", 3)
    change_desc = ""
    match_levels: dict = {}
    last_error = ""
    last_code: str | None = None

    # --- Phase 1: incremental search/replace patch ---
    mods, change_desc = _parse_unified_response(resp)
    if mods:
        diff = DiffApplier.apply_modifications(baseline_code, mods, raw_llm_output=resp or "")
        match_levels = dict(getattr(diff, "match_levels", {}) or {})
        if diff.success and diff.modified_code:
            new_code = diff.modified_code
            last_code = new_code
            pr, err = _verify_code(new_code, problem, timeout)
            if pr is not None:
                print(f"  [unified] ue_{ci}_{ri}{tag} ✓ incremental (match={match_levels})")
                return _build_unified_result(
                    baseline_code, plan_id, bid, new_code, pr, change_desc,
                    "incremental", match_levels, baseline_latency_map, config, problem,
                )
            last_error = err or "verification failed"
        else:
            last_error = "patch apply failed: " + ("; ".join(diff.errors) if diff.errors else "no match")
    elif resp:
        last_error = "no modifications parsed from response"
    else:
        last_error = "LLM returned None"

    # --- Phase 2: full-rewrite fallback (rule-based, no Conductor LLM) ---
    for full in range(max_full):
        user = _build_executor_user(
            problem_str, baseline_code,
            change_desc or "Rewrite the kernel to fix the error and apply the intended optimization.",
            config,
        )
        if last_code is not None and last_error:
            user += (
                f"\n\n# 上次修改失败，请修正\n## 失败的代码\n```python\n{last_code[:3000]}\n```\n"
                f"## 错误信息\n{truncate_error_log(last_error)}"
            )
        resp2 = await _chat(client, model, full_rewrite_system, user, temperature=0.3)
        if resp2 is None:
            last_error = "LLM call failed (full rewrite)"
            continue
        new_code = _extract_code(resp2)
        if new_code is None:
            if "import triton" in resp2 or "def run" in resp2 or "@triton" in resp2:
                new_code = resp2
            else:
                last_error = "No code block found in full-rewrite response"
                continue
        last_code = new_code
        pr, err = _verify_code(new_code, problem, timeout)
        if pr is not None:
            print(f"  [unified] ue_{ci}_{ri}{tag} ✓ full_rewrite (after {full + 1} attempt(s))")
            return _build_unified_result(
                baseline_code, plan_id, bid, new_code, pr, change_desc,
                "full_rewrite", {}, baseline_latency_map, config, problem,
            )
        last_error = err or "verification failed"

    print(f"  [unified] ue_{ci}_{ri}{tag} ✗ failed: {last_error[:120] if last_error else 'unknown'}")
    return {
        "baseline_code": baseline_code, "plan_id": plan_id, "branch_id": bid,
        "sample_id": "0", "error": f"All {max_full} full-rewrite retries exhausted: {last_error}",
        "change_description": change_desc, "edit_mode": "full_rewrite", "match_levels": match_levels,
    }


# Default direction set (priority order: highest payoff first) used when the
# classifier LLM call fails or returns nothing parseable. ②'s directive
# includes a matmul guard so it no-ops on non-dot ops.
_DEFAULT_DIRECTIONS: list[dict] = [
    {"id": 5, "name": "algo_equiv", "directive": "本次聚焦算法等价变换：寻找可预计算/降维的冗余计算（如 GEMM+Sum→matvec 预计算权重和、softmax→online softmax、重复子表达式预计算）。若无可变换结构则跳过。"},
    {"id": 2, "name": "precision_tc", "directive": "本次聚焦精度 & Tensor Core：tl.dot 用 allow_tf32=True、考虑 fp16/bf16 输入、tile≥32。仅当算子含 matmul/dot 时应用，否则空改。"},
    {"id": 3, "name": "mem_layout", "directive": "本次聚焦访存 & 布局：合并全局访问、shared memory tiling、消除 bank conflict、加 num_stages 软件流水线隐藏延迟。"},
    {"id": 4, "name": "fusion", "directive": "本次聚焦算子融合：合并相邻 op（减中间写回显存）。若为单 op kernel 无可合并项则跳过。"},
    {"id": 1, "name": "tile_config", "directive": "本次聚焦 tiling/并行配置：调整 BLOCK_M/N/K、num_warps、num_stages、GROUP_M。优先级最低，autotune 常更可靠。"},
]


async def determine_applicable_directions(
    problem: Problem, config: dict,
    latency: float | None, hw_metrics: dict | None,
) -> list[dict]:
    """Classify which of the 5 optimization directions (①-⑤) apply to this
    operator. Returns ``[{id, name, directive, reason}]`` for applicable
    directions, ordered by expected payoff (highest first).

    One LLM call (temp ``direction_classifier_temp``). Computed **once per
    episode** — operator semantics are stable across iterations, and the
    per-iteration bottleneck is already fed to ``unified_editor`` via
    ``_format_hw_profile`` independently. The NCU bottleneck (when available)
    only adjusts priority ordering, not applicability, so this works under the
    ``noop`` profiler too (judges from op_type + reference alone).

    Self-contained: builds its own client from ``model_backend`` (same pattern
    as ``unified_editor``). Falls back to ``_DEFAULT_DIRECTIONS`` (all 5) on
    LLM/parse failure.
    """
    model_cfg = config.get("model_backend", config["model"])
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])

    prompt_dir = Path(config["prompt_dir"])
    template = _read(str(prompt_dir / "direction_classifier_system.txt"))
    system = _render(
        template,
        op_type_str=_derive_op_type(problem, config) or "(未提供)",
        op_reference=_format_problem(problem),
        skill_context=_load_skill_context_dynamic(config, problem),
        bottleneck_summary=_format_hw_profile(latency, hw_metrics),
    )

    temp = config.get("direction_classifier_temp", 0.3)
    user = "请根据上述算子与 profile，判定适用的优化方向并按指定 JSON 格式输出。"
    resp = await _chat(client, model_cfg["model"], system, user, temperature=temp)
    if not resp:
        print("  [directions] classifier LLM call failed — using default 5 directions")
        return [dict(d) for d in _DEFAULT_DIRECTIONS]

    try:
        m = re.search(r"\{.*\}", resp, re.DOTALL)
        if not m:
            raise ValueError("no JSON object in response")
        raw = json.loads(m.group(0)).get("directions", [])
    except Exception as e:
        print(f"  [directions] classifier parse failed ({e!r}) — using default 5 directions")
        return [dict(d) for d in _DEFAULT_DIRECTIONS]

    valid_names = {d["name"] for d in _DEFAULT_DIRECTIONS}
    out: list[dict] = []
    for d in raw:
        if not isinstance(d, dict) or not d.get("applicable", True):
            continue
        name = str(d.get("name", "")).strip()
        if name not in valid_names:
            continue
        directive = str(d.get("directive", "")).strip()
        if not directive:  # fall back to this direction's default directive
            directive = next(x["directive"] for x in _DEFAULT_DIRECTIONS if x["name"] == name)
        out.append({"id": d.get("id"), "name": name, "directive": directive,
                    "reason": str(d.get("reason", ""))})

    if not out:
        print("  [directions] classifier returned no applicable directions — using default 5")
        return [dict(d) for d in _DEFAULT_DIRECTIONS]
    return out


async def unified_editor(
    candidates: list[dict],
    experiences: list[dict],
    problem: Problem,
    config: dict,
    persistent_lessons: list[dict] | None = None,
    applicable_directions: list[dict] | None = None,
) -> list[dict]:
    """Unified editing agent (v5): merges planner + executor.

    For each candidate, samples `breadth` incremental search/replace patches
    in parallel (diversity via temperature), then verifies each. Falls back to
    full rewrite when a patch fails to apply or verification fails. Returns
    executor-result-shaped dicts directly consumable by select_candidates.

    Episode-local `experiences` and cross-episode `persistent_lessons` are both
    injected into the system prompt (the former appended, the latter via the
    {past_experiences_section} placeholder) — same separation as the classic
    planner.

    Direction-organized frontier (方向 0, opt-in): when ``applicable_directions``
    is provided and ``config.direction_organized_frontier`` is true, sampling
    switches from ``breadth`` identical temperature-sampled patches to one
    patch per applicable direction (each steered by a direction-specific
    directive) plus an optional free-exploration branch. The direction label
    rides on ``branch_id`` so ``select_candidates_by_direction`` can keep one
    patch per direction.
    """
    model_cfg = config.get("model_backend", config["model"])
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])
    system = _build_unified_system(config, problem, persistent_lessons)

    # Inject episode-local experiences into system prompt (after persistent lessons)
    if experiences:
        exp_lines = ["\n# This Episode's Optimization Experiences\n"]
        for i, exp in enumerate(experiences):
            exp_lines.append(f"\n## Experience {i + 1}")
            exp_lines.append(exp.get("summary", json.dumps(exp)))
        system += "\n".join(exp_lines)

    # Full-rewrite fallback reuses executor_system + dynamic skill prepended.
    full_rewrite_system = _build_executor_system(config)
    skill_ctx = _load_skill_context_dynamic(config, problem)
    if skill_ctx:
        full_rewrite_system = skill_ctx + "\n\n---\n\n" + full_rewrite_system

    problem_str = _format_problem(problem)
    breadth = config.get("breadth", 4)
    temperature = config.get("unified_temperature", 0.7)
    direction_mode = bool(config.get("direction_organized_frontier")) and bool(applicable_directions)
    free_explore = direction_mode and config.get("direction_free_explore", True)

    baseline_latency_map = {}
    for c in candidates:
        if c.get("latency_ms"):
            baseline_latency_map[c["code"]] = c["latency_ms"]

    results = []
    for ci, candidate in enumerate(candidates):
        baseline_code = candidate.get("code", "")
        latency = candidate.get("latency_ms")
        hw_metrics = candidate.get("hw_metrics")
        profile_str = _format_hw_profile(latency, hw_metrics)

        # Phase 1: parallel sampling. Direction mode samples one patch per
        # applicable direction (+ optional free_explore); legacy mode samples
        # `breadth` identical temperature-sampled patches.
        if direction_mode:
            users: list[str] = []
            labels: list[str] = []
            for d in applicable_directions:
                users.append(_build_unified_user(
                    baseline_code, problem_str, profile_str, config,
                    direction_directive=d["directive"]))
                labels.append(f"dir_{d['id']}_{d['name']}")
            if free_explore:
                users.append(_build_unified_user(
                    baseline_code, problem_str, profile_str, config,
                    direction_directive=""))
                labels.append("free_explore")
            print(f"  [unified] candidate {ci}: directional sampling {len(users)} patches "
                  f"({len(applicable_directions)} dirs, free_explore={'on' if free_explore else 'off'}) (temp={temperature})")
            raw = await asyncio.gather(*[
                _chat(client, model_cfg["model"], system, u, temperature) for u in users
            ])
            pairs: list[tuple] = [(r, lab) for r, lab in zip(raw, labels) if r is not None]
        else:
            user = _build_unified_user(baseline_code, problem_str, profile_str, config)
            print(f"  [unified] candidate {ci}: sampling {breadth} incremental patches (temp={temperature})")
            responses = await _gather_llm(
                client, model_cfg["model"], system, user, n=breadth, temperature=temperature,
            )
            pairs = [(r, None) for r in responses]

        # Phase 2: verify + fallback (sequential — GPU/CUDA ops are not concurrency-safe).
        # branch_id=None (legacy) → _unified_edit_one falls back to str(ci).
        for ri, (resp, label) in enumerate(pairs):
            result = await _unified_edit_one(
                ci, ri, resp, baseline_code, problem, config, client, model_cfg["model"],
                baseline_latency_map, problem_str, full_rewrite_system,
                branch_id=label,
            )
            results.append(result)

    return results
