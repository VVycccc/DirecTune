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
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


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


def run_code_checker(code: str) -> Tuple[bool, Optional[str]]:
    """Run all static checks. Returns (passed, error_message)."""
    for check_name, check_fn in [
        ("syntax", check_syntax),
        ("compile", check_compile),
        ("imports", check_imports),
        ("stray_text", check_stray_text),
    ]:
        ok, msg = check_fn(code)
        if not ok:
            logger.info(f"CodeChecker [{check_name}]: FAIL — {msg}")
            return False, f"[code_checker:{check_name}] {msg}"
        logger.debug(f"CodeChecker [{check_name}]: OK")
    logger.info("CodeChecker: All checks passed")
    return True, None
