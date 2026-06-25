"""Multi-worker parallel kernel generation with refinement loop.

Modes:
  - v1 (gen_mode="v1"): single LLM call + refinement (original)
  - v2 (gen_mode="v2"): Designer → Coder → Conductor (AKG-inspired, algorithmic diagnosis)
  - v3 (gen_mode="v3"): enhanced v2 — taxonomy Conductor + FixCodeGen + codegen_router
  - akg (gen_mode="akg", default): full AKG frontend via vendored LangGraphTask (coder_only_workflow)

Borrowed and adapted from KernelAgent and AKG patterns.
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from openai import AsyncOpenAI

from triton_backend import (
    Problem,
    ValidationResult,
    _normalize_shape,
    adaptive_rel_tol,
    anti_pytorch_check,
    compile_triton,
    record_usage,
    run_isolated_validation,
    validate_problem_shapes,
)
from fix_code_gen import (
    fix_code_with_llm,
    truncate_error_log,
)
from skill_loader import load_skills, get_skill_contents
from code_checker import run_code_checker

# ── AKG vendored frontend ─────────────────────────────────────────────
_AKG_ROOT = str(Path(__file__).resolve().parent / "akg_frontend")
if _AKG_ROOT not in sys.path:
    sys.path.insert(0, _AKG_ROOT)

_akg_imports_ok = False
try:
    from akg_agents.op.langgraph_op.task import LangGraphTask
    from akg_agents.op.config.config_validator import load_config as akg_load_config
    from akg_agents.core.async_pool.task_pool import TaskPool as AkgTaskPool
    from akg_agents.core.worker.manager import register_local_worker as akg_register_worker
    _akg_imports_ok = True
except ImportError as e:
    print(f"[Generator] AKG frontend not available: {e}")
    LangGraphTask = None  # type: ignore
    akg_load_config = None  # type: ignore
    AkgTaskPool = None  # type: ignore
    akg_register_worker = None  # type: ignore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _extract_code(text: str) -> str | None:
    """Extract Python code from LLM output.

    Supports two formats:
    1. Markdown-wrapped: ```python ... ``` (v1-v4 convention)
    2. Pure code: no markdown wrapping (AKG convention)
    """
    if not text:
        return None
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # AKG format: pure code output, no markdown wrapping.
    # Return the whole text — it should be pure Python code.
    if text.strip():
        return text.strip()
    return None


def _render(template: str, **kwargs) -> str:
    result = template
    for key, value in kwargs.items():
        result = result.replace("{" + key + "}", str(value))
    return result


def _extract_expanded_reference(problem: Problem) -> str:
    """返回完整 reference（含 Model 类 + run）。
    通用 run() 调 Model.forward()，需要 Model 类，不能截断 expanded 段（截断会丢 Model）。"""
    return problem.reference


def _validation_error_report(stage: str, validation: ValidationResult) -> str:
    payload = {
        "stage": stage,
        "failure_kind": validation.failure_kind,
        "details": validation.details,
        "stdout_tail": (validation.stdout or "")[-1200:],
        "stderr_tail": (validation.stderr or "")[-1200:],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _extract_ops_from_plan(plan: str) -> list[str]:
    """Extract operation names from a dispatch plan or optimization plan."""
    ops = []
    for pat in [
        r'\b(matmul|linear|gemm|conv|relu|gelu|sigmoid|tanh|mish|leaky_relu|softmax|sum|mean|max|mul|add|div|sub|clamp|group_norm|batch_norm|layer_norm|max_pool|avg_pool|swish)\b'
    ]:
        found = re.findall(pat, plan, re.IGNORECASE)
        ops.extend(f.lower() for f in found)
    return list(dict.fromkeys(ops))


def _extract_codegen_status(metadata: dict) -> tuple[bool, str]:
    """Check LLM response metadata for anomalies BEFORE verification.

    Returns:
        (codegen_invalid, reason) — reason is "0a_truncated", "0b_content_filtered",
        "0a_reasoning_only", etc.
    """
    if metadata.get("content_filtered"):
        return True, "0b_content_filtered"
    truncated = metadata.get("truncated", False)
    reasoning_only = metadata.get("reasoning_only", False)
    if truncated and reasoning_only:
        return True, "0a_truncated_reasoning_only"
    if truncated:
        return True, "0a_truncated"
    if reasoning_only:
        return True, "0a_reasoning_only"
    return False, ""


def _parse_conductor_decision(raw: str) -> tuple[str, str]:
    """Parse Conductor JSON output. Returns (decision, suggestion).

    Falls back to ("coder", raw_text) on parse failure.
    """
    text = raw.strip()
    # Strip markdown code fence if present
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]
        text = "\n".join(lines).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return "coder", raw

    decision = data.get("decision", "coder").strip().lower()
    suggestion = data.get("suggestion", "")

    if decision not in ("coder", "fix_code_gen", "finish"):
        decision = "coder"

    return decision, suggestion


def _format_history(history: list[dict], last_n: int = 5) -> str:
    """Format last N history entries for Conductor prompt."""
    if not history:
        return "(无历史尝试)"
    lines = []
    recent = history[-last_n:]
    for i, h in enumerate(recent):
        lines.append(f"### 尝试 #{i + 1}")
        lines.append(f"**错误**: {h.get('error', '')[:300]}")
        lines.append(f"**建议**: {h.get('suggestion', '')[:300]}")
        lines.append("---")
    lines.append("**重要提示**：如果相同错误模式已经出现多次，应选择 finish 而非继续重试。")
    return "\n".join(lines)


async def _chat(client, model, system, user, temperature=0.7, max_tokens=20000):
    """Call LLM with retry. Returns (content, metadata) tuple.

    metadata keys: finish_reason, content_len, reasoning_len, truncated,
                   content_filtered, reasoning_only
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    for attempt in range(5):
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=600,
            )
            choice = resp.choices[0]
            content = choice.message.content
            finish_reason = getattr(choice, "finish_reason", "") or ""
            reasoning_content = getattr(choice.message, "reasoning_content", None) or ""
            metadata = {
                "finish_reason": finish_reason,
                "content_len": len(content or ""),
                "reasoning_len": len(reasoning_content),
                "truncated": finish_reason == "length",
                "content_filtered": finish_reason == "content_filter",
                "reasoning_only": bool((not content) and reasoning_content),
            }
            record_usage(resp)
            return content, metadata
        except Exception:
            if attempt == 4:
                return None, {}
            await asyncio.sleep(2 ** attempt)
    return None, {}


# ---------------------------------------------------------------------------
# v2: Designer → Coder → Conductor (AKG-inspired)
# ---------------------------------------------------------------------------

async def _worker_v2(
    worker_id: int,
    designer_system: str,
    designer_user: str,
    coder_system: str,
    coder_user_template: str,
    conductor_template: str,
    problem: Problem,
    model_cfg: dict,
    success_event: asyncio.Event,
    max_refinements: int,
    temperature: float,
    rag_store=None,
    ops_hint: list[str] | None = None,
    weights: dict | None = None,
    # v3/v4 enhancement
    v3_mode: bool = False,
    conductor_v3_template: str = "",
    fix_code_gen_template: str = "",
    model_fast_cfg: dict | None = None,
    skill_contents: str = "",
    enable_code_checker: bool = True,
) -> dict | None:
    """AKG-inspired worker: Designer → Coder → (Conductor → Coder|FixCodeGen)* refinement.

    v3_mode=True enables: taxonomy Conductor, FixCodeGen, codegen_router, safety nets.
    """
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])
    reference_source = _extract_expanded_reference(problem)
    model = model_cfg["model"]

    # ---- Step 1: Designer → algorithm sketch ----
    sketch, _ = await _chat(client, model, designer_system, designer_user, temperature)
    if sketch is None:
        print(f"  [W{worker_id}] Designer LLM call failed")
        return None
    print(f"  [W{worker_id}] Designer sketch: {len(sketch)} chars")

    # ---- Step 2: RAG retrieval ----
    rag_text = "(无相似实现)"
    if rag_store is not None and ops_hint:
        try:
            results = rag_store.query(ops=ops_hint, topk=3)
            rag_text = rag_store.format_for_prompt(results)
            if results:
                print(f"  [W{worker_id}] RAG: {len(results)} similar implementations found")
        except Exception as e:
            print(f"  [W{worker_id}] RAG query failed: {e}")

    # ---- Step 3: Coder → Triton code (v4: skill-aware) ----
    effective_coder_system = coder_system
    if v3_mode and skill_contents:
        effective_coder_system = skill_contents + "\n\n---\n\n" + coder_system

    coder_user = _render(
        coder_user_template,
        sketch=sketch,
        rag_examples=rag_text,
        kernel_code=baseline_code_fallback(problem),
    )
    code, code_meta = await _chat(client, model, effective_coder_system, coder_user, temperature)
    if code is None:
        return None

    # v3: codegen_router — detect LLM output anomalies before extraction
    if v3_mode:
        codegen_invalid, cg_reason = _extract_codegen_status(code_meta)
        if codegen_invalid:
            print(f"  [W{worker_id}] codegen_router: {cg_reason}, routing to Conductor")
            # Build error text for 0a/0b diagnosis
            if code_meta.get("content_filtered"):
                error_text = f"[content_filtered] finish_reason=content_filter"
            elif code_meta.get("reasoning_only"):
                error_text = f"[reasoning_only] reasoning consumed all {code_meta.get('reasoning_len', 0)} tokens, no content generated"
            else:
                error_text = f"[truncated] finish_reason=length, content_len={code_meta.get('content_len', 0)}"
            conductor_user = _render(
                conductor_v3_template, sketch=sketch, code=code or "(no code — LLM output was empty)",
                error=error_text, history="(无历史尝试)",
            )
            diagnosis, _ = await _chat(client, model, "", conductor_user, temperature=0.3)
            if diagnosis is None:
                return None
            decision, suggestion = _parse_conductor_decision(diagnosis)
            print(f"  [W{worker_id}] Conductor (0a/0b): decision={decision}")
            # For 0a/0b, always route to coder with shorter-output suggestion
            if decision == "finish":
                return None
            # Regenerate with suggestion
            coder_refine_user = _render(
                coder_user_template, sketch=sketch, rag_examples=rag_text,
                kernel_code=baseline_code_fallback(problem),
            )
            coder_refine_user += f"\n\n# 上次失败诊断与修正建议\n{suggestion}"
            new_code, _ = await _chat(client, model, coder_system, coder_refine_user, temperature=0.3)
            if new_code:
                extracted = _extract_code(new_code)
                if extracted:
                    code = extracted
            if code is None:
                return None
        else:
            code = _extract_code(code)
    else:
        code = _extract_code(code)

    if code is None:
        return None

    # ---- Safety nets (v3 only) ----
    total_steps = 0
    max_total_steps = 20
    max_repeat_agent = 3
    consecutive_coder = 0
    consecutive_fix = 0
    history: list[dict] = []

    # ---- Step 4: Validate + Conductor-guided refinement ----
    for rnd in range(max_refinements + 1):
        if success_event.is_set():
            return None

        # Anti-PyTorch check
        violation = anti_pytorch_check(code)
        if violation:
            if rnd >= max_refinements and not v3_mode:
                return None
            error_text = f"[anti_pytorch_check] {violation}"
            new_code = await _handle_failure(
                worker_id, client, model, error_text, code, sketch, rag_text,
                effective_coder_system, coder_user_template, problem,
                conductor_template, conductor_v3_template, fix_code_gen_template,
                model_fast_cfg, v3_mode, history,
                total_steps, max_total_steps,
                consecutive_coder, consecutive_fix, max_repeat_agent,
            )
            if new_code is None:
                if v3_mode and total_steps >= max_total_steps:
                    return None
                continue
            code = new_code
            continue

        # v4: CodeChecker — static checks before GPU compilation
        if v3_mode and enable_code_checker:
            ck_ok, ck_msg = run_code_checker(code)
            if not ck_ok:
                if rnd >= max_refinements and not v3_mode:
                    return None
                print(f"  [W{worker_id} r{rnd}] CodeChecker fail: {ck_msg[:120]}")
                error_text = ck_msg
                new_code = await _handle_failure(
                    worker_id, client, model, error_text, code, sketch, rag_text,
                    effective_coder_system, coder_user_template, problem,
                    conductor_template, conductor_v3_template, fix_code_gen_template,
                    model_fast_cfg, v3_mode, history,
                    total_steps, max_total_steps,
                    consecutive_coder, consecutive_fix, max_repeat_agent,
                )
                if new_code is None:
                    if v3_mode and total_steps >= max_total_steps:
                        return None
                    continue
                code = new_code
                continue

        # Compile
        fn, err = compile_triton(code)
        if fn is None:
            if rnd >= max_refinements and not v3_mode:
                return None
            error_text = f"[compile_error] {err}"
            new_code = await _handle_failure(
                worker_id, client, model, error_text, code, sketch, rag_text,
                effective_coder_system, coder_user_template, problem,
                conductor_template, conductor_v3_template, fix_code_gen_template,
                model_fast_cfg, v3_mode, history,
                total_steps, max_total_steps,
                consecutive_coder, consecutive_fix, max_repeat_agent,
            )
            if new_code is None:
                if v3_mode and total_steps >= max_total_steps:
                    return None
                continue
            code = new_code
            continue

        # Validate
        validation = run_isolated_validation(
            kernel_source=code,
            reference_source=reference_source,
            problem=problem,
            rel_tol=adaptive_rel_tol(problem),
            abs_tol=1e-5,
            timeout_seconds=120,
            device="cuda",
            weights=weights,
        )
        if not validation.success:
            fail_msg = str(validation.details.get('message') or validation.stderr or validation.stdout)[:200]
            print(f"  [W{worker_id} r{rnd}] validation fail ({validation.failure_kind}): {fail_msg}")
            if rnd >= max_refinements and not v3_mode:
                return None
            error_text = _validation_error_report("validation", validation)
            new_code = await _handle_failure(
                worker_id, client, model, error_text, code, sketch, rag_text,
                effective_coder_system, coder_user_template, problem,
                conductor_template, conductor_v3_template, fix_code_gen_template,
                model_fast_cfg, v3_mode, history,
                total_steps, max_total_steps,
                consecutive_coder, consecutive_fix, max_repeat_agent,
            )
            if new_code is None:
                if v3_mode and total_steps >= max_total_steps:
                    return None
                continue
            code = new_code
            continue

        # Success — benchmark
        success_event.set()

        try:
            inputs = []
            for spec in problem.inputs:
                shape, err = _normalize_shape(spec.get("shape"))
                if err:
                    print(f"  [W{worker_id}] Benchmark skipped: invalid shape {err}")
                    lat = None
                    break
                dtype = getattr(torch, spec["dtype"])
                if shape is None:
                    t = torch.randn((), dtype=dtype, device="cuda")
                else:
                    t = torch.randn(*shape, dtype=dtype, device="cuda")
                inputs.append(t)
            else:
                from triton_backend import benchmark
                lat = benchmark(fn, *inputs)
        except Exception:
            lat = None
        finally:
            torch.cuda.empty_cache()

        # Store successful code in RAG
        if rag_store is not None and code and lat:
            try:
                rag_store.add(
                    code=code, op_type=problem.name,
                    ops=ops_hint or [],
                    shapes=[inp.get("shape") for inp in problem.inputs],
                    latency_ms=lat,
                )
            except Exception:
                pass

        return {
            "worker_id": worker_id,
            "code": code,
            "latency_ms": lat,
            "refinement_rounds": rnd,
            "sketch": sketch,
        }

    return None


async def _handle_failure(
    worker_id: int,
    client,
    model: str,
    error_text: str,
    code: str,
    sketch: str,
    rag_text: str,
    coder_system: str,
    coder_user_template: str,
    problem: Problem,
    conductor_template: str,
    conductor_v3_template: str,
    fix_code_gen_template: str,
    model_fast_cfg: dict | None,
    v3_mode: bool,
    history: list[dict],
    total_steps: int,   # passed by value, caller reads back after
    max_total_steps: int,
    consecutive_coder: int,
    consecutive_fix: int,
    max_repeat_agent: int,
) -> str | None:
    """Unified failure handler. Returns new code, or None to give up."""
    if not v3_mode:
        # Original v2 behavior: algorithmic Conductor → always full Coder regeneration
        conductor_user = _render(
            conductor_template, sketch=sketch, code=code, error=error_text,
        )
        diagnosis, _ = await _chat(client, model, "", conductor_user, temperature=0.3)
        if diagnosis is None:
            return None
        coder_refine_user = _render(
            coder_user_template, sketch=sketch, rag_examples=rag_text,
            kernel_code=baseline_code_fallback(problem),
        )
        coder_refine_user += f"\n\n# 上次失败诊断与修正建议\n{diagnosis}"
        new_code, _ = await _chat(client, model, coder_system, coder_refine_user, temperature=0.3)
        if new_code:
            extracted = _extract_code(new_code)
            if extracted:
                return extracted
        return code

    # === v3 mode: taxonomy Conductor + FixCodeGen routing + safety nets ===

    # Safety net: total steps
    total_steps += 1
    if total_steps > max_total_steps:
        print(f"  [W{worker_id}] Max total steps ({max_total_steps}) reached, giving up")
        return None

    # Render Conductor_v3 prompt
    history_text = _format_history(history, last_n=5)
    conductor_user = _render(
        conductor_v3_template, sketch=sketch, code=code,
        error=truncate_error_log(error_text), history=history_text,
    )
    diagnosis, _ = await _chat(client, model, "", conductor_user, temperature=0.3)
    if diagnosis is None:
        return None

    # Parse structured decision
    decision, suggestion = _parse_conductor_decision(diagnosis)
    print(f"  [W{worker_id}] Conductor: decision={decision}")

    # Track history
    history.append({
        "code": code[:500],
        "error": error_text[:500],
        "suggestion": suggestion[:500],
    })
    if len(history) > 5:
        history = history[-5:]

    if decision == "finish":
        # AKG-style: never give up on Conductor's say-so.
        # Conductor may misjudge hardware errors (shared memory, OOM) as unfixable.
        # Always fall through to full Coder regeneration with the suggestion.
        print(f"  [W{worker_id}] Conductor suggested FINISH, overriding → retry Coder: {suggestion[:120]}")
        decision = "coder"

    if decision == "fix_code_gen":
        # AKG-style: structural errors can't be fixed by local edits.
        # Skip FixCodeGen entirely for tiling/memory/OOM issues — go straight to Coder.
        _structural_kw = ("shared memory", "out of resource", "CUDA out of memory",
                          "out of memory", "OOM")
        if any(kw.lower() in error_text.lower() for kw in _structural_kw):
            print(f"  [W{worker_id}] Error is structural (tiling/memory), skipping FixCodeGen → Coder rewrite")
            decision = "coder"
        elif consecutive_fix >= max_repeat_agent:
            print(f"  [W{worker_id}] FixCodeGen repeated {max_repeat_agent} times, falling back to Coder")
            decision = "coder"
        else:
            # Invoke FixCodeGen
            fast_cfg = model_fast_cfg or {"url": client.base_url, "model": model, "api_key": client.api_key}
            fix_client = AsyncOpenAI(base_url=fast_cfg["url"], api_key=fast_cfg["api_key"])
            result = await fix_code_with_llm(
                client=fix_client,
                model=fast_cfg["model"],
                fix_code_gen_template=fix_code_gen_template,
                original_code=code,
                error_log=truncate_error_log(error_text),
                conductor_suggestion=suggestion,
                temperature=0.1,
            )
            if result and result.success:
                print(f"  [W{worker_id}] FixCodeGen: {result.applied_count} edits applied (levels={result.match_levels})")
                return result.modified_code
            else:
                errs = result.errors if result else ["LLM call failed"]
                print(f"  [W{worker_id}] FixCodeGen failed ({errs[0][:80] if errs else 'unknown'}), falling back to Coder")
                decision = "coder"

    if decision == "coder":
        # Check repeat limit
        if consecutive_coder >= max_repeat_agent:
            print(f"  [W{worker_id}] Coder repeated {max_repeat_agent} times, giving up")
            return None
        # Full Coder regeneration with suggestion
        coder_refine_user = _render(
            coder_user_template, sketch=sketch, rag_examples=rag_text,
            kernel_code=baseline_code_fallback(problem),
        )
        coder_refine_user += f"\n\n# 上次失败诊断与修正建议\n{suggestion}"
        new_code, _ = await _chat(client, model, coder_system, coder_refine_user, temperature=0.3)
        if new_code:
            extracted = _extract_code(new_code)
            if extracted:
                return extracted
        return code

    return None


def baseline_code_fallback(problem: Problem) -> str:
    """返回函数式展开段（ref_expanded），给 LLM 看。

    LLM 只看函数式展开（_weights + _torch.nn.functional.*），不看 nn.Module source
    —— 避免照抄 nn.Linear/load_state_dict 触发 anti_pytorch 回归。
    验证用 problem.reference 里的 run()（通用 Model(x)），不受此函数影响
    （验证器找 ref/run，ref_expanded 永不被调用）。

    - 有 EXPANDED + UNIVERSAL RUN 标记：返回 EXPANDED 段（_weights_path/_init_weights/ref_expanded）
    - 有 EXPANDED 但无 UNIVERSAL RUN：返回 EXPANDED 段到末尾
    - 无 EXPANDED 标记（level1 / 旧格式）：返回完整 reference（保持现有行为）
    """
    ref = problem.reference
    expanded_marker = "# --- EXPANDED REFERENCE (函数式，给 LLM 看) ---"
    expanded_marker_legacy = "# --- EXPANDED REFERENCE (shows actual computation) ---"

    expanded_idx = ref.find(expanded_marker)
    if expanded_idx < 0:
        expanded_idx = ref.find(expanded_marker_legacy)
    if expanded_idx < 0:
        return ref.strip()  # level1 / 旧格式：无展开段，保持现有行为

    universal_marker = "# --- UNIVERSAL RUN"
    universal_idx = ref.find(universal_marker, expanded_idx)
    if universal_idx > expanded_idx:
        return ref[expanded_idx:universal_idx].strip()
    return ref[expanded_idx:].strip()


# ---------------------------------------------------------------------------
# v3: single-step generation, simple error feedback (no Designer/Conductor)
# ---------------------------------------------------------------------------


async def _worker_v3(
    worker_id: int,
    system: str,
    user: str,
    problem: Problem,
    model_cfg: dict,
    success_event: asyncio.Event,
    max_refinements: int,
    temperature: float,
    weights: dict | None = None,
) -> dict | None:
    """Single LLM call → compile → validate → simple error feedback retry."""
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])
    reference_source = _extract_expanded_reference(problem)
    model = model_cfg["model"]

    # Single LLM call to generate code
    code, _ = await _chat(client, model, system, user, temperature)
    if code is None:
        return None
    code = _extract_code(code)
    if code is None:
        return None

    for rnd in range(max_refinements + 1):
        if success_event.is_set():
            return None

        # Anti-PyTorch check
        violation = anti_pytorch_check(code)
        if violation:
            if rnd >= max_refinements:
                return None
            retry_user = f"""你的代码触发了反 PyTorch 检测：{violation}

【要求】
- 不要调用任何 torch.xxx 算子（如 torch.matmul, torch.relu, F.softmax 等）
- 所有计算必须用 Triton kernel（tl.xxx）实现
- 完整重写整个 kernel
- 只输出 ```python 代码块"""
            new_code, _ = await _chat(
                client, model, "", retry_user,
                temperature=0.3,
            )
            if new_code:
                extracted = _extract_code(new_code)
                if extracted:
                    code = extracted
            continue

        # Compile
        fn, err = compile_triton(code)
        if fn is None:
            if rnd >= max_refinements:
                return None
            compile_err = truncate_error_log(err or "unknown", max_len=3000)
            print(f"  [W{worker_id} r{rnd}] compile error: {compile_err[:120]}")
            retry_user = f"""编译失败，请分析错误并重写整个 kernel。

【编译错误】
{compile_err}

【要求】
- 完整重写 Triton kernel
- 检查 @triton.jit 装饰器、tl.constexpr 参数、类型注解
- 检查 tl.load/tl.store 的参数顺序和 mask 用法
- 只输出 ```python 代码块"""
            new_code, _ = await _chat(
                client, model, "", retry_user,
                temperature=0.3,
            )
            if new_code:
                extracted = _extract_code(new_code)
                if extracted:
                    code = extracted
            continue

        # Validate
        validation = run_isolated_validation(
            kernel_source=code,
            reference_source=reference_source,
            problem=problem,
            rel_tol=adaptive_rel_tol(problem),
            abs_tol=1e-5,
            timeout_seconds=120,
            device="cuda",
            weights=weights,
        )
        if not validation.success:
            fail_msg = str(validation.details.get('message') or validation.stderr or validation.stdout)
            fail_msg = truncate_error_log(fail_msg, max_len=3000)
            fail_kind = validation.failure_kind or "unknown"
            print(f"  [W{worker_id} r{rnd}] validation fail ({fail_kind}): {fail_msg[:120]}")
            if rnd >= max_refinements:
                return None

            # Build a rich retry prompt — AKG-style: full error, targeted hints
            retry_hints = []
            if fail_kind == "runtime":
                if "out of resource: shared memory" in fail_msg:
                    retry_hints.append("Shared memory 溢出 → 减小 BLOCK_SIZE 或使用更小的 tile。当前硬件限制 101KB/SM。")
                elif "CUDA out of memory" in fail_msg or "out of memory" in fail_msg:
                    retry_hints.append("显存不足 → 减少同时持有的张量，逐块计算并及时释放。")
                elif "illegal memory access" in fail_msg or "out of bounds" in fail_msg:
                    retry_hints.append("越界访问 → 检查 mask 和边界条件，确保 offset + BLOCK 不超过张量维度。")
                else:
                    retry_hints.append("运行时错误 → 仔细检查索引计算、mask 条件、数据类型匹配。")
            elif fail_kind == "compile_error":
                retry_hints.append("编译错误 → 检查 Triton 语法、constexpr 参数、tl.load/store 调用是否正确。")
            elif fail_kind == "numerical_mismatch":
                retry_hints.append("数值不匹配 → 检查计算公式、dtype 转换、数值稳定性（如 softmax 用 online 算法）。")
            elif fail_kind in ("subprocess_error", "reference_fail"):
                retry_hints.append("验证脚本错误 → 检查 kernel 输入输出 shape/dtype 是否与 reference 一致。")

            retry_user = f"""你的 Triton kernel 验证失败，请分析错误并重写整个 kernel。

【错误类型】{fail_kind}
【完整错误】
{fail_msg}

【修复建议】
{chr(10).join(f'- {h}' for h in retry_hints)}

【要求】
- 完整重写 Triton kernel，不要只是微调
- 如果涉及 tiling，确保 BLOCK_SIZE 适配 101KB shared memory 限制
- 注意边界条件、mask、dtype 转换
- 只输出 ```python 代码块"""
            new_code, _ = await _chat(
                client, model, "", retry_user,
                temperature=0.3,
            )
            if new_code:
                extracted = _extract_code(new_code)
                if extracted:
                    code = extracted
            continue

        # Success — benchmark
        success_event.set()
        lat = None
        try:
            inputs = []
            for spec in problem.inputs:
                shape, err = _normalize_shape(spec.get("shape"))
                if err:
                    print(f"  [W{worker_id}] Benchmark skipped: invalid shape {err}")
                    lat = None
                    break
                dtype = getattr(torch, spec["dtype"])
                if shape is None:
                    t = torch.randn((), dtype=dtype, device="cuda")
                else:
                    t = torch.randn(*shape, dtype=dtype, device="cuda")
                inputs.append(t)
            else:
                from triton_backend import benchmark
                lat = benchmark(fn, *inputs)
        except Exception:
            lat = None
        finally:
            torch.cuda.empty_cache()

        return {
            "worker_id": worker_id,
            "code": code,
            "latency_ms": lat,
            "refinement_rounds": rnd,
        }

    return None


# ---------------------------------------------------------------------------
# v1: original single-step generator (kept as fallback)
# ---------------------------------------------------------------------------

async def _worker(
    worker_id: int,
    executor_system: str,
    executor_user: str,
    refinement_template: str,
    problem: Problem,
    model_cfg: dict,
    success_event: asyncio.Event,
    max_refinements: int,
    temperature: float,
    weights: dict | None = None,
) -> dict | None:
    """One worker: generate Triton, validate in subprocess, refine on failure."""
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])
    reference_source = _extract_expanded_reference(problem)

    code, _ = await _chat(client, model_cfg["model"], executor_system, executor_user, temperature)
    if code is None:
        return None
    code = _extract_code(code)
    if code is None:
        return None

    for rnd in range(max_refinements + 1):
        if success_event.is_set():
            return None

        violation = anti_pytorch_check(code)
        if violation:
            if rnd >= max_refinements:
                return None
            refine_user = _render(
                refinement_template,
                error=_validation_error_report(
                    "anti_pytorch_check",
                    type("V", (), {
                        "failure_kind": "anti_cheat",
                        "details": {"message": violation},
                        "stdout": "",
                        "stderr": violation,
                    })(),
                ),
                code=code,
            )
            new_code, _ = await _chat(client, model_cfg["model"], "", refine_user, temperature=0.3)
            if new_code:
                extracted = _extract_code(new_code)
                if extracted:
                    code = extracted
            continue

        fn, err = compile_triton(code)
        if fn is None:
            if rnd >= max_refinements:
                return None
            refine_user = _render(
                refinement_template,
                error=json.dumps(
                    {
                        "stage": "compile",
                        "failure_kind": "compile_error",
                        "details": {"message": err},
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                code=code,
            )
            new_code, _ = await _chat(client, model_cfg["model"], "", refine_user, temperature=0.3)
            if new_code:
                extracted = _extract_code(new_code)
                if extracted:
                    code = extracted
            continue

        validation = run_isolated_validation(
            kernel_source=code,
            reference_source=reference_source,
            problem=problem,
            rel_tol=adaptive_rel_tol(problem),
            abs_tol=1e-5,
            timeout_seconds=120,
            device="cuda",
            weights=weights,
        )
        if not validation.success:
            print(f"  [W{worker_id} r{rnd}] validation fail ({validation.failure_kind}): {str(validation.details.get('message') or validation.stderr or validation.stdout)[:120]}")
            if rnd >= max_refinements:
                return None
            refine_user = _render(
                refinement_template,
                error=_validation_error_report("validation", validation),
                code=code,
            )
            new_code, _ = await _chat(client, model_cfg["model"], "", refine_user, temperature=0.3)
            if new_code:
                extracted = _extract_code(new_code)
                if extracted:
                    code = extracted
            continue

        success_event.set()

        try:
            inputs = []
            for spec in problem.inputs:
                shape, err = _normalize_shape(spec.get("shape"))
                if err:
                    print(f"  [W{worker_id}] Benchmark skipped: invalid shape {err}")
                    lat = None
                    break
                dtype = getattr(torch, spec["dtype"])
                if shape is None:
                    t = torch.randn((), dtype=dtype, device="cuda")
                else:
                    t = torch.randn(*shape, dtype=dtype, device="cuda")
                inputs.append(t)
            else:
                from triton_backend import benchmark
                lat = benchmark(fn, *inputs)
        except Exception:
            lat = None
        finally:
            torch.cuda.empty_cache()

        return {
            "worker_id": worker_id,
            "code": code,
            "latency_ms": lat,
            "refinement_rounds": rnd,
        }

    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def generate_kernel(
    problem: Problem,
    baseline_code: str,
    optimization_plan: str,
    config: dict,
    weights: dict | None = None,
) -> dict | None:
    """Generate a verified Triton kernel via multi-worker competition.

    Supports three modes controlled by ``config["gen_mode"]``:

    - ``"v1"``: original single-step LLM call + refinement
    - ``"v2"``: AKG-inspired Designer → Coder → Conductor flow with RAG
    - ``"v3"`` (default): single LLM call + simple error feedback retry

    If *weights* is provided, it is passed through to the validation subprocess
    so the reference function can receive ``weights=...`` as a keyword argument.
    """
    ok, shape_err = validate_problem_shapes(problem)
    if not ok:
        print(f"[Generator] Invalid problem shapes: {shape_err}")
        return None

    gen_mode = config.get("gen_mode", "akg")
    prompt_dir = Path(config["prompt_dir"])
    model_cfg = config.get("model_frontend", config["model"])
    num_workers = config.get("gen_workers", 1)
    max_refinements = config.get("gen_refinement_rounds", 4)
    temperature = config.get("gen_temperature", 0.7)

    if gen_mode == "akg":
        # Full AKG LangGraph frontend (default) — coder_only_workflow
        return await _generate_kernel_akg(
            problem, baseline_code, optimization_plan, config,
            weights=weights,
        )
    elif gen_mode == "v1":
        return await _generate_kernel_v1(
            problem, baseline_code, optimization_plan, config,
            prompt_dir, model_cfg, num_workers, max_refinements, temperature,
            weights=weights,
        )
    elif gen_mode == "v2":
        return await _generate_kernel_v2(
            problem, baseline_code, optimization_plan, config,
            prompt_dir, model_cfg, num_workers, max_refinements, temperature,
            weights=weights, enhanced=False, v4_mode=False,
        )
    elif gen_mode == "v4":
        # v4: AKG codegen_v4 prompts + skills + CodeChecker + FixCodeGen
        return await _generate_kernel_v2(
            problem, baseline_code, optimization_plan, config,
            prompt_dir, model_cfg, num_workers, max_refinements, temperature,
            weights=weights, enhanced=True, v4_mode=True,
        )
    else:
        # v3: Designer → Coder retry loop
        return await _generate_kernel_v2(
            problem, baseline_code, optimization_plan, config,
            prompt_dir, model_cfg, num_workers, max_refinements, temperature,
            weights=weights, enhanced=True, v4_mode=False,
        )


async def _generate_kernel_v1(
    problem, baseline_code, optimization_plan, config,
    prompt_dir, model_cfg, num_workers, max_refinements, temperature,
    weights: dict | None = None,
) -> dict | None:
    """Original single-step generation path."""
    executor_system = _read(str(prompt_dir / "executor_system.txt"))
    if "{triton_api_ref}" in executor_system:
        ref_path = prompt_dir / "triton_api_reference.md"
        if ref_path.exists():
            executor_system = executor_system.replace("{triton_api_ref}", _read(str(ref_path)))

    executor_user_template = _read(str(prompt_dir / "executor_user.txt"))
    refinement_template = _read(str(prompt_dir / "refinement.txt"))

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
    problem_str = "\n".join(lines)
    executor_user = _render(
        executor_user_template,
        problem_code=problem_str,
        kernel_code=baseline_code,
        optimization_plan=optimization_plan,
    )

    success_event = asyncio.Event()
    tasks = [
        _worker(i, executor_system, executor_user, refinement_template,
                problem, model_cfg, success_event, max_refinements, temperature,
                weights=weights)
        for i in range(num_workers)
    ]
    results = await asyncio.gather(*tasks)
    for r in results:
        if r is not None:
            print(f"[Generator] Worker {r['worker_id']} won in {r['refinement_rounds']} refinement rounds, latency={r['latency_ms']}")
            return r
    print("[Generator] All workers failed")
    return None


async def _generate_kernel_v2(
    problem, baseline_code, optimization_plan, config,
    prompt_dir, model_cfg, num_workers, max_refinements, temperature,
    weights: dict | None = None,
    enhanced: bool = False,
    v4_mode: bool = False,
) -> dict | None:
    """AKG-inspired Designer → Coder → Conductor path with RAG.

    enhanced=True (v3 mode): taxonomy Conductor + FixCodeGen + codegen_router + safety nets.
    v4_mode=True: use AKG-ported codegen_v4 prompts + skills + CodeChecker.
    """
    mode_label = "v4" if v4_mode else ("v3" if enhanced else "v2")

    # Load prompts
    designer_system = _read(str(prompt_dir / "designer_system.txt"))
    designer_user_template = _read(str(prompt_dir / "designer_user.txt"))

    if v4_mode:
        # Use AKG-ported unified codegen prompts
        coder_system = _read(str(prompt_dir / "codegen_v4_system.txt"))
        coder_user_template = _read(str(prompt_dir / "codegen_v4_user.txt"))
        print(f"[Generator v4] Loaded codegen_v4 prompts")
    else:
        coder_system = _read(str(prompt_dir / "coder_system.txt"))
        coder_user_template = _read(str(prompt_dir / "coder_user.txt"))

    if "{triton_api_ref}" in coder_system:
        ref_path = prompt_dir / "triton_api_reference.md"
        if ref_path.exists():
            coder_system = coder_system.replace("{triton_api_ref}", _read(str(ref_path)))
    if v4_mode and "{skills_section}" in coder_system:
        # v4 prompt has a skills placeholder; populated below
        pass
    conductor_template = _read(str(prompt_dir / "conductor_diagnose.txt"))

    # v3/v4: load additional prompts + skills
    conductor_v3_template = ""
    fix_code_gen_template = ""
    model_fast_cfg = None
    skill_contents = ""
    enable_code_checker = True
    if enhanced:
        v3_path = prompt_dir / "conductor_v3.txt"
        if v3_path.exists():
            conductor_v3_template = _read(str(v3_path))
            print(f"[Generator {mode_label}] Loaded conductor_v3.txt ({len(conductor_v3_template)} chars)")
        fcg_path = prompt_dir / "fix_code_gen.txt"
        if fcg_path.exists():
            fix_code_gen_template = _read(str(fcg_path))
            print(f"[Generator {mode_label}] Loaded fix_code_gen.txt ({len(fix_code_gen_template)} chars)")
        model_fast_cfg = config.get("model_fast") or model_cfg

        # v4: load skills and populate {skills_section} placeholder
        skill_dir = config.get("skill_dir", "skills")
        if Path(skill_dir).exists():
            try:
                skills = load_skills(skill_dir)
                # 只塞 fundamental + example（~26KB），省掉 guide/implementation（73KB→26KB，省 65% token）
                # guide 类（operator_guides 32KB / patterns_optimization 25KB）留给 search 的 unified_editor
                skill_contents = get_skill_contents(skills, categories=["fundamental", "example"])
                print(f"[Generator {mode_label}] Loaded {len(skills)} skills ({len(skill_contents)} chars)")
                if v4_mode and "{skills_section}" in coder_system:
                    coder_system = coder_system.replace("{skills_section}", skill_contents)
            except Exception as e:
                print(f"[Generator {mode_label}] Skill loading skipped: {e}")
        elif v4_mode:
            # v4 without skills: remove placeholder
            if "{skills_section}" in coder_system:
                coder_system = coder_system.replace("{skills_section}", "")
        enable_code_checker = config.get("enable_code_checker", True)

    # RAG store
    rag_store = None
    rag_path = config.get("rag_store_path", "output/rag_store.json")
    try:
        from rag_store import RagStore
        rag_store = RagStore(rag_path)
        # Auto-import from existing outputs on first use
        if not rag_store.entries:
            imported = rag_store.import_from_output(config.get("output_dir", "output"))
            if imported:
                print(f"[Generator] RAG: imported {imported} kernels from output/")
    except Exception as e:
        print(f"[Generator] RAG init skipped: {e}")

    # Extract operation hints from plan for RAG query
    ops_hint = _extract_ops_from_plan(optimization_plan)

    # Build Designer user prompt
    designer_user = _render(
        designer_user_template,
        optimization_plan=optimization_plan,
        kernel_code=baseline_code,
        rag_examples=rag_store.format_for_prompt(
            rag_store.query(ops=ops_hint, topk=3) if rag_store else []
        ),
    )

    success_event = asyncio.Event()
    tasks = [
        _worker_v2(
            i, designer_system, designer_user,
            coder_system, coder_user_template, conductor_template,
            problem, model_cfg, success_event,
            max_refinements, temperature,
            rag_store, ops_hint,
            weights=weights,
            v3_mode=enhanced,
            conductor_v3_template=conductor_v3_template,
            fix_code_gen_template=fix_code_gen_template,
            model_fast_cfg=model_fast_cfg,
            skill_contents=skill_contents,
            enable_code_checker=enable_code_checker,
        )
        for i in range(num_workers)
    ]
    results = await asyncio.gather(*tasks)
    for r in results:
        if r is not None:
            print(f"[Generator {mode_label}] Worker {r['worker_id']} won in {r['refinement_rounds']} refinement rounds, latency={r['latency_ms']}")
            return r
    print(f"[Generator {mode_label}] All workers failed")
    return None


async def _generate_kernel_v3(
    problem, baseline_code, optimization_plan, config,
    prompt_dir, model_cfg, num_workers, max_refinements, temperature,
    weights: dict | None = None,
) -> dict | None:
    """Single-step generation with simple error feedback."""

    # Load prompts
    system = _read(str(prompt_dir / "generate_v3_system.txt"))
    if "{triton_api_ref}" in system:
        ref_path = prompt_dir / "triton_api_reference.md"
        if ref_path.exists():
            system = system.replace("{triton_api_ref}", _read(str(ref_path)))

    user_template = _read(str(prompt_dir / "generate_v3_user.txt"))

    # RAG
    rag_store = None
    ops_hint = _extract_ops_from_plan(optimization_plan)
    rag_text = ""
    rag_path = config.get("rag_store_path", "output/rag_store.json")
    try:
        from rag_store import RagStore
        rag_store = RagStore(rag_path)
        if not rag_store.entries:
            rag_store.import_from_output(config.get("output_dir", "output"))
        if ops_hint:
            results = rag_store.query(ops=ops_hint, topk=3)
            rag_text = rag_store.format_for_prompt(results)
    except Exception as e:
        print(f"[Generator v3] RAG init skipped: {e}")

    user = _render(
        user_template,
        optimization_plan=optimization_plan,
        kernel_code=baseline_code,
        rag_examples=rag_text,
    )

    success_event = asyncio.Event()
    tasks = [
        _worker_v3(
            i, system, user,
            problem, model_cfg, success_event,
            max_refinements, temperature,
            weights=weights,
        )
        for i in range(num_workers)
    ]
    results = await asyncio.gather(*tasks)
    for r in results:
        if r is not None:
            print(f"[Generator v3] Worker {r['worker_id']} won in {r['refinement_rounds']} refinement rounds, latency={r['latency_ms']}")
            return r
    print("[Generator v3] All workers failed")
    return None


# ---------------------------------------------------------------------------
# AKG mode: full vendored LangGraphTask (replaces pipeline)
# ---------------------------------------------------------------------------

def _extract_akg_task_desc(reference: str) -> str:
    """Extract the AKG-compatible task description from a Level 2 reference.

    Strips accelopt-triton-specific expanded reference sections so AKG's
    KernelVerifier sees only the original nn.Module + get_inputs/get_init_inputs.
    """
    markers = [
        "\n# --- EXPANDED REFERENCE ---",
        "\n# Frozen weights",
        "\nimport torch as _torch",
    ]
    for marker in markers:
        idx = reference.find(marker)
        if idx > 0:
            reference = reference[:idx]
    return reference.strip()


async def _generate_kernel_akg(
    problem, baseline_code, optimization_plan, config,
    weights: dict | None = None,
) -> dict | None:
    """Generate a Triton kernel using the full AKG LangGraph frontend.

    Mirrors :file:`akg_compare_test.py:run_akg()` — creates a LangGraphTask
    with coder_only_workflow, registers a local CUDA worker, and runs the
    graph until success or timeout.

    The AKG frontend handles: skill selection, j2 prompt rendering,
    Coder→CodeChecker→Verifier→Conductor→FixCodeGen routing, safety nets.
    """
    if not _akg_imports_ok:
        print("[Generator AKG] AKG frontend imports failed — falling back to v3")
        return None

    model_cfg = config.get("model_frontend", config.get("model"))
    if not model_cfg:
        model_cfg = {"url": "https://api.openai.com/v1", "model": "gpt-4", "api_key": ""}
    timeout_per_gen = config.get("timeout_seconds", 600)

    # Bridge accelopt config.yaml → AKG env vars (AKG reads AIKG_* for API config)
    _prev_akg_env = {}
    for _key in ("AIKG_BASE_URL", "AIKG_API_KEY", "AIKG_MODEL_NAME",
                 "AKG_AGENTS_BASE_URL", "AKG_AGENTS_API_KEY", "AKG_AGENTS_MODEL_NAME"):
        _prev_akg_env[_key] = os.environ.get(_key, "")
    os.environ["AIKG_BASE_URL"] = model_cfg.get("url", "")
    os.environ["AIKG_API_KEY"] = model_cfg.get("api_key", "")
    os.environ["AIKG_MODEL_NAME"] = model_cfg.get("model", "")
    # Also set AKG_AGENTS_* variants
    os.environ["AKG_AGENTS_BASE_URL"] = model_cfg.get("url", "")
    os.environ["AKG_AGENTS_API_KEY"] = model_cfg.get("api_key", "")
    os.environ["AKG_AGENTS_MODEL_NAME"] = model_cfg.get("model", "")

    # Build AKG-compatible task description
    task_desc = _extract_akg_task_desc(problem.reference)
    op_name = f"accel_{problem.name}"
    print(f"[Generator AKG] op_name={op_name}, task_desc={len(task_desc)} chars")

    try:
        # 1. Register local worker for cuda:0
        await akg_register_worker([0], backend="cuda", arch="a100")

        # 2. Load AKG config for triton_cuda + coder_only workflow
        akg_config = akg_load_config("triton_cuda", backend="cuda")

        # 3. Create LangGraphTask
        task = LangGraphTask(
            op_name=op_name,
            task_desc=task_desc,
            task_id="0",
            dsl="triton_cuda",
            backend="cuda",
            arch="a100",
            config=akg_config,
            framework="torch",
            workflow="coder_only_workflow",
        )

        # 4. Run via TaskPool (mirrors akg_compare_test.py)
        pool = AkgTaskPool()
        pool.create_task(task.run)
        t0 = time.time()
        results = await asyncio.wait_for(
            pool.wait_all(), timeout=timeout_per_gen,
        )
        elapsed = time.time() - t0

        for _, success, _final_state in results:
            if success:
                # Extract generated code from final state
                final_code = _final_state.get("coder_code", "")
                if not final_code:
                    print(f"[Generator AKG] Success but no coder_code in state")
                    return None

                print(f"[Generator AKG] PASSED in {elapsed:.1f}s, code={len(final_code)} chars")

                # AKG outputs ModelNew class; shim with def run() for our verifier.
                # 关键：用 .pt frozen 权重覆盖 ModelNew 的 manual_seed(0) 权重（按参数顺序+形状
                # copy，绕过 ModelNew 改层名导致 load_state_dict key 不匹配），使 ModelNew 权重
                # 与 v5 reference(.pt seed42) 对齐，run_isolated_validation 能通过。
                if "class ModelNew" in final_code and "def run(" not in final_code:
                    import re as _re
                    _wp_match = _re.search(r"_weights_path\s*=\s*['\"]([^'\"]+)['\"]", problem.reference)
                    _wp = _wp_match.group(1) if _wp_match else ""
                    final_code = final_code + f"""

# --- accelopt shim (.pt weights aligned, cached) ---
{task_desc}

_weights_path = "{_wp}"
_MODEL = None
def run(x, *args):
    global _MODEL
    if _MODEL is None:
        torch.manual_seed(0)
        _MODEL = ModelNew(*get_init_inputs())
        _ref = Model(*get_init_inputs())
        _ref.load_state_dict(torch.load(_weights_path, map_location='cpu', weights_only=True))
        _rp = list(_ref.parameters()); _np = list(_MODEL.parameters())
        for _pn, _pr in zip(_np, _rp):
            if _pn.shape == _pr.shape:
                _pn.data.copy_(_pr.data)
        _MODEL = _MODEL.to(x.device).eval()
    return _MODEL(x, *args)
"""

                # Benchmark via accelopt's triton_backend
                lat = None
                try:
                    fn, err = compile_triton(final_code)
                    if fn is None:
                        print(f"[Generator AKG] Compile error after AKG success: {err[:120]}")
                    else:
                        inputs = []
                        for spec in problem.inputs:
                            shape, shape_err = _normalize_shape(spec.get("shape"))
                            if shape_err:
                                break
                            dtype = getattr(torch, spec["dtype"])
                            if shape is None:
                                t = torch.randn((), dtype=dtype, device="cuda")
                            else:
                                t = torch.randn(*shape, dtype=dtype, device="cuda")
                            inputs.append(t)
                        else:
                            from triton_backend import benchmark
                            lat = benchmark(fn, *inputs)
                        print(f"[Generator AKG] latency={lat}")
                except Exception:
                    pass
                finally:
                    torch.cuda.empty_cache()

                return {
                    "worker_id": 0,
                    "code": final_code,
                    "latency_ms": lat,
                    "refinement_rounds": _final_state.get("step_count", 0),
                }
            else:
                err = _final_state.get("verifier_error", "") if isinstance(_final_state, dict) else str(_final_state)
                print(f"[Generator AKG] FAILED in {elapsed:.1f}s: {err[:200]}")

    except asyncio.TimeoutError:
        print(f"[Generator AKG] TIMEOUT after {timeout_per_gen}s")
    except Exception as e:
        print(f"[Generator AKG] Error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

    return None
