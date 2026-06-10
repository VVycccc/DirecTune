"""Fuser: LLM-driven subgraph decomposition for complex PyTorch models.

Given a PyTorch Model class with a forward() method, extracts independently
fusible sub-operations. Each subgraph becomes a standalone problem that
Generator can handle.
"""

import json
import re
from pathlib import Path

from openai import AsyncOpenAI


def _read(path: str) -> str:
    with open(path) as f:
        return f.read()


def _extract_json(text: str) -> list | None:
    """Extract JSON array from LLM response with multiple fallback strategies."""
    if not text or not text.strip():
        return None

    # Strategy 1: fenced JSON block ```json [...] ```
    m = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 2: fenced block without json tag ``` [...] ```
    m = re.search(r"```\s*(\[.*?\])\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 3: find outermost balanced [...] using bracket counting
    start = text.find("[")
    if start >= 0:
        depth = 0
        end = -1
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end > start:
            candidate = text[start:end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                # Strategy 4: repair common JSON issues and retry
                repaired = _repair_json(candidate)
                if repaired is not None:
                    return repaired

    return None


def _repair_json(text: str) -> list | None:
    """Attempt to repair common JSON formatting errors from LLM output."""
    import re as _re
    candidate = text.strip()

    # Remove trailing commas before ] or }
    candidate = _re.sub(r",\s*(\]|\})", r"\1", candidate)

    # Remove single-line comments (// ...)
    candidate = _re.sub(r"//[^\n]*", "", candidate)

    # Try parsing after repairs
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Try converting single-quoted strings to double-quoted (carefully)
    # Only attempt for simple cases: replace '...' with "..." when it looks like a JSON string value
    try:
        # Simple approach: replace all single quotes with double quotes
        # This is risky but worth trying as last resort
        repaired2 = candidate.replace("'", '"')
        return json.loads(repaired2)
    except json.JSONDecodeError:
        pass

    return None


def _shape_signature(sg: dict) -> str:
    """Stable shape-based key for deduplication."""
    inputs_key = json.dumps(
        [[i.get("shape")] for i in sorted(sg.get("inputs", []), key=lambda x: x.get("name", ""))]
    )
    outputs_key = json.dumps(sg.get("output", {}).get("shape"))
    weights_key = json.dumps(
        {k: v for k, v in sorted((sg.get("weight_shapes") or {}).items())}
    )
    return f"{inputs_key}|{outputs_key}|{weights_key}"


def _validate_subgraph(item: dict) -> str | None:
    if not isinstance(item.get("ops"), list) or not item.get("ops"):
        return "missing or empty ops"
    if not isinstance(item.get("inputs"), list) or not item.get("inputs"):
        return "missing inputs"
    output = item.get("output")
    if not isinstance(output, dict):
        return "missing output"
    for inp in item.get("inputs", []):
        shape = inp.get("shape")
        if shape is not None and not isinstance(shape, list):
            return f"input {inp.get('name', '?')} has non-list shape"
    out_shape = output.get("shape")
    if out_shape is not None and not isinstance(out_shape, list):
        return "output shape must be a list or null"
    ref_code = item.get("reference_code")
    if not isinstance(ref_code, str) or not ref_code.strip():
        return "missing reference_code"
    return None


async def extract_subgraphs(problem_source: str, config: dict) -> list[dict]:
    """Analyze PyTorch Model and return list of subgraph dicts.

    Includes retry logic: if the JSON can't be parsed, the LLM is asked to
    correct its output (up to 2 additional attempts).
    """
    model_cfg = config.get("model_frontend", config["model"])
    client = AsyncOpenAI(base_url=model_cfg["url"], api_key=model_cfg["api_key"])
    prompt_dir = Path(config["prompt_dir"])

    system = _read(str(prompt_dir / "extract_subgraphs.txt"))
    user = system.replace("{problem_code}", problem_source)

    MAX_ATTEMPTS = 3
    messages = [{"role": "user", "content": user}]

    for attempt in range(MAX_ATTEMPTS):
        resp = await client.chat.completions.create(
            model=model_cfg["model"],
            messages=messages,
            temperature=0.3 if attempt == 0 else 0.1,  # Lower temperature on retries
            max_tokens=8000,
        )
        content = resp.choices[0].message.content or ""

        items = _extract_json(content)
        if items:
            break  # Success

        if attempt < MAX_ATTEMPTS - 1:
            print(f"[Fuser] JSON parse failed (attempt {attempt + 1}/{MAX_ATTEMPTS}), retrying...")
            print(f"[Fuser] Raw response (first 200 chars): {content[:200]}")
            # Add assistant response + correction request to message history
            messages.append({"role": "assistant", "content": content})
            messages.append({
                "role": "user",
                "content": (
                    "Your response was not valid JSON. You MUST output ONLY a JSON array, "
                    "with no other text before or after. The array must contain valid JSON "
                    "objects. Return ONLY:\n"
                    '```json\n[{"id": "...", "type": "...", "ops": [...], "inputs": [...], '
                    '"output": {...}, "weight_shapes": {...}, "reference_code": "..."}]\n```'
                ),
            })
        else:
            print(f"[Fuser] Failed to extract JSON after {MAX_ATTEMPTS} attempts")
            print(f"[Fuser] Final response (first 300 chars): {content[:300]}")
            return []

    # Deduplicate by shape signature
    seen = {}
    for item in items:
        err = _validate_subgraph(item)
        if err:
            print(f"[Fuser] Dropping invalid subgraph {item.get('id', '?')}: {err}")
            continue
        sig = _shape_signature(item)
        if sig in seen:
            seen[sig]["count"] = seen[sig].get("count", 1) + 1
        else:
            item["count"] = 1
            seen[sig] = item

    result = list(seen.values())
    print(f"[Fuser] Extracted {len(items)} subgraphs, {len(result)} unique")
    return result
