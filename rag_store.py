"""Lightweight RAG store for successful Triton kernel implementations.

Stores verified kernel code with metadata, retrieves similar implementations
by operation-type overlap and shape similarity.  No external dependencies
beyond the standard library.

Usage::

    store = RagStore("output/rag_store.json")
    store.add(code="...", op_type="gemm", ops=["linear", "mul", "leaky_relu"],
              shapes=[[1024, 8192]], latency_ms=0.405)
    results = store.query(ops=["linear", "gelu"], shapes=[[512, 4096]], topk=3)
"""

import json
import os
import re
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _op_overlap(ops_a: list[str], ops_b: list[str]) -> float:
    """Jaccard-like overlap score between two operation lists."""
    if not ops_a or not ops_b:
        return 0.0
    set_a = set(ops_a)
    set_b = set(ops_b)
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def _shape_similarity(shapes_a: list[list[int]], shapes_b: list[list[int]]) -> float:
    """Heuristic shape similarity: compares first tensor's first 2 dims (M, K)."""
    if not shapes_a or not shapes_b:
        return 0.5  # unknown → neutral
    a = shapes_a[0]
    b = shapes_b[0]
    if len(a) < 2 or len(b) < 2:
        return 0.5
    # Compare the "leading dimensions" ratio
    ratio_m = min(a[0], b[0]) / max(a[0], b[0]) if a[0] and b[0] else 0.5
    ratio_k = min(a[-1], b[-1]) / max(a[-1], b[-1]) if a[-1] and b[-1] else 0.5
    return (ratio_m + ratio_k) / 2.0


# ---------------------------------------------------------------------------
# RagStore
# ---------------------------------------------------------------------------

class RagStore:
    """JSON-backed store of successful kernel implementations with metadata."""

    def __init__(self, path: str = "output/rag_store.json"):
        self.path = Path(path)
        self.entries: list[dict[str, Any]] = []
        if self.path.exists():
            try:
                self.entries = json.loads(self.path.read_text())
            except (json.JSONDecodeError, OSError):
                self.entries = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=2, ensure_ascii=False))

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add(
        self,
        code: str,
        op_type: str = "",
        ops: list[str] | None = None,
        shapes: list[list[int]] | None = None,
        latency_ms: float | None = None,
        speedup: float | None = None,
    ) -> None:
        """Insert (or update) an entry keyed by a hash of the code."""
        import hashlib
        code_hash = hashlib.md5(code.encode()).hexdigest()

        # Replace existing entry with same hash
        self.entries = [e for e in self.entries if e.get("code_hash") != code_hash]
        self.entries.append({
            "code_hash": code_hash,
            "code": code,
            "op_type": op_type,
            "ops": ops or [],
            "shapes": shapes or [],
            "latency_ms": latency_ms,
            "speedup": speedup,
        })
        self._save()

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        ops: list[str] | None = None,
        shapes: list[list[int]] | None = None,
        op_type: str = "",
        topk: int = 3,
        min_op_overlap: float = 0.3,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k most similar entries.

        Scoring = 0.6 × op_overlap + 0.4 × shape_similarity.
        """
        scored: list[tuple[float, dict]] = []
        for entry in self.entries:
            op_score = _op_overlap(ops or [], entry.get("ops", []))
            if op_score < min_op_overlap:
                continue
            shape_score = _shape_similarity(shapes or [], entry.get("shapes", []))
            total = 0.6 * op_score + 0.4 * shape_score
            scored.append((total, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:topk]]

    def format_for_prompt(self, results: list[dict[str, Any]]) -> str:
        """Render query results as a string suitable for injection into prompts."""
        if not results:
            return "(无相似实现)"

        parts = []
        for i, entry in enumerate(results):
            parts.append(f"### 相似实现 {i + 1}")
            parts.append(f"- 操作类型: {entry.get('op_type', '?')}")
            parts.append(f"- 操作链: {entry.get('ops', [])}")
            parts.append(f"- 形状: {entry.get('shapes', [])}")
            if entry.get("latency_ms"):
                parts.append(f"- 延迟: {entry['latency_ms']:.4f} ms")
            if entry.get("speedup"):
                parts.append(f"- 加速比: {entry['speedup']:.2f}x")
            parts.append("")
            parts.append("```python")
            parts.append(entry.get("code", ""))
            parts.append("```")
            parts.append("")
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Bulk import from output directories
    # ------------------------------------------------------------------

    def import_from_output(self, output_dir: str = "output") -> int:
        """Scan output directory for champion.json files and import successful kernels."""
        count = 0
        root = Path(output_dir)
        for champ_path in root.rglob("champion.json"):
            try:
                data = json.loads(champ_path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            code = data.get("code", "")
            if not code or len(code) < 100:
                continue
            latency = data.get("latency_ms")
            speedup = data.get("speedup_vs_baseline")
            if latency is None:
                continue

            # Extract ops from code heuristically
            ops = self._extract_ops_from_code(code)
            shapes = data.get("shapes") or []

            self.add(
                code=code,
                op_type=data.get("op_type", ""),
                ops=ops,
                shapes=shapes,
                latency_ms=latency,
                speedup=speedup,
            )
            count += 1
        return count

    @staticmethod
    def _extract_ops_from_code(code: str) -> list[str]:
        """Heuristic: scan code for known operation patterns."""
        patterns = [
            (r"tl\.dot", "matmul"),
            (r"tl\.load", "load"),
            (r"tl\.store", "store"),
            (r"leaky_relu|tl\.math\.relu|F\.relu|_torch\.relu|torch\.relu", "relu"),
            (r"tl\.math\.sigmoid|_torch\.sigmoid|torch\.sigmoid", "sigmoid"),
            (r"tl\.math\.tanh|_torch\.tanh|torch\.tanh", "tanh"),
            (r"gelu", "gelu"),
            (r"softmax", "softmax"),
            (r"tl\.sum|torch\.sum|_torch\.sum", "sum"),
            (r"tl\.max|torch\.max|_torch\.max", "max"),
            (r"mish", "mish"),
            (r"group_norm|GroupNorm", "group_norm"),
            (r"batch_norm|BatchNorm", "batch_norm"),
            (r"layer_norm|LayerNorm", "layer_norm"),
            (r"conv|Conv", "conv"),
        ]
        found = []
        code_lower = code.lower()
        for pattern, label in patterns:
            if re.search(pattern, code, re.IGNORECASE):
                found.append(label)
        return list(dict.fromkeys(found))  # deduplicate, preserve order
