# Copyright 2026 accelopt-triton contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Static code checker for generated Triton kernels.

Performs fast pre-flight checks (no GPU, no LLM) before
passing code to the expensive compile+validate pipeline:
  1. ast.parse — syntax errors
  2. py_compile — stricter compilation
  3. importlib — module availability
  4. Stray Chinese/Unicode text detection
  5. DSL compliance — anti-cheat: detect torch high-level ops replacing Triton kernels
  6. Autotune compliance — @triton.autotune must include restore_value
"""

import ast
import importlib.util
import logging
import os
import py_compile
import re
import tempfile
import tokenize
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DSL compliance policy — ported from AKG op/config/code_checker.yaml
# ---------------------------------------------------------------------------

_TRITON_DECORATORS: Set[str] = {"jit", "autotune", "heuristics"}
_TRITON_MODULE_NAME: str = "triton"

# Hard blacklist — forbidden in forward() even when a Triton kernel IS launched.
# These ops being delegated to torch means we're not optimizing at all.
_TORCH_COMPUTE_OPS_HARD: Set[str] = {
    # Matrix / linear algebra
    "matmul", "mm", "bmm", "addmm", "addmv", "addbmm", "baddbmm",
    "einsum", "dot", "mv", "inner", "outer", "linear",
    # Convolution
    "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    # Compound activations (reduction + exp)
    "softmax", "log_softmax", "logsumexp",
    # Other complex ops
    "embedding",
}

# Soft blacklist — forbidden in forward() only when NO Triton kernel is launched.
# Once a kernel is present, these may be legitimate pre/post processing.
_TORCH_COMPUTE_OPS_SOFT: Set[str] = {
    # Simple activations
    "relu", "gelu", "silu", "sigmoid", "tanh", "leaky_relu", "elu",
    "hardswish", "mish",
    # Simple elementwise math
    "exp", "log", "sqrt", "rsqrt", "pow", "sin", "cos", "abs",
    "clamp", "clamp_min", "clamp_max",
    # Simple reductions
    "sum", "mean", "prod", "amax", "amin", "argmax", "argmin",
    # Pool / norm — soft to unblock strided reductions
    "layer_norm", "batch_norm", "group_norm", "instance_norm",
    "max_pool1d", "max_pool2d", "max_pool3d",
    "avg_pool1d", "avg_pool2d", "avg_pool3d",
    "adaptive_avg_pool2d",
    "interpolate", "cumsum", "cumprod",
}

_TORCH_CALL_PREFIXES: Set[str] = {"torch", "F"}


# ---------------------------------------------------------------------------
# Public check wrappers
# ---------------------------------------------------------------------------


def check_syntax(code: str) -> Tuple[bool, Optional[str]]:
    """Check Python syntax via ast.parse."""
    try:
        ast.parse(code)
    except SyntaxError as e:
        msg = f"SyntaxError at line {e.lineno}, col {e.offset}: {e.msg}"
        return False, msg[:300]
    return True, None


def check_compile(code: str) -> Tuple[bool, Optional[str]]:
    """Check Python compilation via py_compile (stricter than ast.parse)."""
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="code_check_")
        os.close(fd)
        Path(tmp_path).write_text(code)
        py_compile.compile(tmp_path, doraise=True)
    except py_compile.PyCompileError as e:
        msg = f"CompileError: {str(e)}"[:300]
        return False, msg
    except Exception as e:
        return False, f"Compile check failed: {str(e)}"[:300]
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return True, None


def check_imports(code: str) -> Tuple[bool, Optional[str]]:
    """Check that all import statements resolve to available modules."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, "Cannot parse code for import check"

    missing = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod_name = alias.name.split(".")[0]
                if importlib.util.find_spec(mod_name) is None:
                    missing.append(mod_name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                mod_name = node.module.split(".")[0]
                # Skip relative imports and known optional modules
                if node.level == 0 and importlib.util.find_spec(mod_name) is None:
                    missing.append(node.module.split(".")[0])

    if missing:
        unique = list(dict.fromkeys(missing))
        return False, f"Unavailable imports: {', '.join(unique[:5])}"
    return True, None


def check_stray_text(code: str) -> Tuple[bool, Optional[str]]:
    """Detect stray Chinese/Unicode characters in code (outside comments/strings).

    Uses tokenize to skip comments and string literals, then checks
    remaining tokens for CJK characters.
    """
    cjk_ranges = [
        (0x4E00, 0x9FFF),   # CJK Unified Ideographs
        (0x3400, 0x4DBF),   # CJK Extension A
        (0xF900, 0xFAFF),   # CJK Compatibility Ideographs
        (0x3040, 0x309F),   # Hiragana
        (0x30A0, 0x30FF),   # Katakana
        (0xAC00, 0xD7AF),   # Hangul
    ]

    def _is_cjk(ch: str) -> bool:
        cp = ord(ch)
        return any(lo <= cp <= hi for lo, hi in cjk_ranges)

    try:
        tokens = tokenize.generate_tokens(iter(code.splitlines(keepends=True)).__next__)
        for tok in tokens:
            if tok.type in (tokenize.COMMENT, tokenize.STRING, tokenize.ENCODING,
                            tokenize.ENDMARKER, tokenize.NEWLINE, tokenize.NL):
                continue
            cjk_chars = [ch for ch in tok.string if _is_cjk(ch)]
            if len(cjk_chars) >= 3:
                snippet = tok.string[:80]
                return False, f"Stray CJK text in code token: '{snippet}'"
    except tokenize.TokenError:
        pass  # fall through to pass
    return True, None


# ---------------------------------------------------------------------------
# Step 5: DSL compliance — anti-cheat (ported from AKG)
# ---------------------------------------------------------------------------


def _is_triton_decorator(node: ast.expr) -> bool:
    """Check if an AST decorator node is @triton.jit / @triton.autotune / @triton.heuristics."""
    if isinstance(node, ast.Attribute):
        return (
            isinstance(node.value, ast.Name)
            and node.value.id == _TRITON_MODULE_NAME
            and node.attr in _TRITON_DECORATORS
        )
    if isinstance(node, ast.Call):
        return _is_triton_decorator(node.func)
    return False


def _collect_triton_kernels(tree: ast.Module) -> Set[str]:
    """Collect all function names decorated with @triton.jit / @triton.autotune."""
    kernels: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if _is_triton_decorator(dec):
                    kernels.add(node.name)
                    break
    return kernels


def _collect_kernel_launches(tree: ast.Module, kernel_names: Set[str]) -> Set[str]:
    """Find kernel[grid](args) call syntax and return launched kernel names."""
    launched: Set[str] = set()
    for node in ast.walk(tree):
        # kernel[grid](args) → Call(func=Subscript(value=Name(id='kernel')))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            value = node.func.value
            if isinstance(value, ast.Name) and value.id in kernel_names:
                launched.add(value.id)
    return launched


def _scan_torch_calls(tree: ast.Module) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
    """Scan AST for torch.* / F.* calls. Returns (hard_calls, soft_calls)."""
    hard_calls: List[Tuple[int, str]] = []
    soft_calls: List[Tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            mod = node.func.value
            method = node.func.attr
            if isinstance(mod, ast.Name) and mod.id in _TORCH_CALL_PREFIXES:
                label = f"{mod.id}.{method}"
                if method in _TORCH_COMPUTE_OPS_HARD:
                    hard_calls.append((node.lineno or 0, label))
                elif method in _TORCH_COMPUTE_OPS_SOFT:
                    soft_calls.append((node.lineno or 0, label))

        # @ operator (matmul)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            hard_calls.append((node.lineno or 0, "@ (matmul operator)"))

    return hard_calls, soft_calls


def check_dsl_compliance(code: str) -> Tuple[bool, Optional[str]]:
    """Detect when generated code uses torch high-level ops instead of Triton kernels.

    Checks:
      A. No @triton.jit kernel defined → hard fail
      B. Kernel defined but not launched (kernel[grid](...)) → hard fail
      C. Hard-banned torch ops (matmul, conv, softmax, etc.) → always fail
      D. Soft-banned torch ops (relu, exp, sum, etc.) → fail only when
         no Triton kernel is launched
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, "Cannot parse code for DSL compliance check"

    # A. Find Triton kernel definitions
    triton_kernels = _collect_triton_kernels(tree)

    if not triton_kernels:
        return False, (
            "DSL compliance: No @triton.jit decorated kernel found. "
            "Code may be using torch high-level APIs instead of Triton. "
            "Define at least one @triton.jit function and launch it via kernel[grid](...)."
        )

    # B. Find kernel launches
    launched_kernels = _collect_kernel_launches(tree, triton_kernels)
    kernels_not_launched = not launched_kernels

    # C/D. Scan for torch compute calls
    hard_calls, soft_calls = _scan_torch_calls(tree)

    msgs: List[str] = []

    if kernels_not_launched:
        msgs.append(
            f"Triton kernel(s) {sorted(triton_kernels)} defined but never launched "
            f"via kernel[grid](...)."
        )

    if hard_calls:
        labels = list(dict.fromkeys(label for _, label in hard_calls))
        msgs.append(
            f"Hard-banned torch ops in generated code: {', '.join(labels[:8])} "
            f"({len(hard_calls)} occurrence(s)). These must be implemented in Triton kernels."
        )

    if soft_calls and kernels_not_launched:
        labels = list(dict.fromkeys(label for _, label in soft_calls))
        msgs.append(
            f"Soft-banned torch ops with no kernel launched: {', '.join(labels[:8])} "
            f"({len(soft_calls)} occurrence(s)). Either launch a Triton kernel or "
            f"move these into the kernel."
        )
    elif soft_calls:
        labels = list(dict.fromkeys(label for _, label in soft_calls))
        logger.debug(
            f"DSL compliance: {len(soft_calls)} soft torch ops found "
            f"({', '.join(labels[:5])}) but Triton kernel is launched — allowed as pre/post processing."
        )

    if msgs:
        return False, "DSL compliance: " + " ".join(msgs)

    return True, None


# ---------------------------------------------------------------------------
# Step 6: Autotune compliance
# ---------------------------------------------------------------------------

_AUTOTUNE_RE = re.compile(r"@triton\.autotune\s*\(")
_RESTORE_VALUE_RE = re.compile(r"restore_value\s*=")


def check_autotune(code: str) -> Tuple[bool, Optional[str]]:
    """If @triton.autotune is used, it must include restore_value= parameter.

    Without restore_value, autotune benchmark re-runs the kernel per config
    and output buffers pollute across configs, breaking verification.
    """
    match = _AUTOTUNE_RE.search(code)
    if not match:
        return True, None  # No autotune → pass

    # Extract the autotune(...) block to check for restore_value
    start = match.start()
    paren_depth = 0
    end = start
    for i in range(start, len(code)):
        if code[i] == '(':
            paren_depth += 1
        elif code[i] == ')':
            paren_depth -= 1
            if paren_depth == 0:
                end = i + 1
                break

    autotune_block = code[start:end]

    if not _RESTORE_VALUE_RE.search(autotune_block):
        autotune_line = code[:start].count('\n') + 1
        return False, (
            f"@triton.autotune at line {autotune_line} is missing restore_value parameter. "
            "Add restore_value=['output_ptr', ...] listing all kernel output pointers."
        )

    return True, None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_code_checker(code: str) -> Tuple[bool, Optional[str]]:
    """Run all static checks. Returns (passed, error_message)."""
    for check_name, check_fn in [
        ("syntax", check_syntax),
        ("compile", check_compile),
        ("imports", check_imports),
        ("stray_text", check_stray_text),
        ("dsl_compliance", check_dsl_compliance),
        ("autotune", check_autotune),
    ]:
        ok, msg = check_fn(code)
        if not ok:
            logger.info(f"CodeChecker [{check_name}]: FAIL — {msg}")
            return False, f"[code_checker:{check_name}] {msg}"
        logger.debug(f"CodeChecker [{check_name}]: OK")
    logger.info("CodeChecker: All checks passed")
    return True, None
