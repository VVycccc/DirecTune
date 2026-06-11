# Copyright 2026 accelopt-triton contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# ...

"""Simplified skill loader — parses YAML frontmatter from SKILL.md files."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml


@dataclass
class Skill:
    name: str
    category: str       # fundamental, guide, example, fix, implementation, method
    content: str         # markdown body (without frontmatter)
    metadata: dict       # full frontmatter dict
    path: str            # source file path


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Parse YAML frontmatter between --- markers. Returns (metadata, body)."""
    m = re.match(r'^---\s*\n(.*?)\n---\s*\n', text, re.DOTALL)
    if not m:
        return {}, text
    try:
        metadata = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        metadata = {}
    body = text[m.end():]
    return metadata, body


def load_skills(skill_dir: str) -> Dict[str, Skill]:
    """Recursively load all SKILL.md / .md files from a directory.

    Returns dict keyed by skill name.
    """
    skills: Dict[str, Skill] = {}
    root = Path(skill_dir)
    if not root.exists():
        return skills

    for md_file in sorted(root.rglob("*.md")):
        try:
            text = md_file.read_text()
        except Exception:
            continue
        metadata, body = _parse_frontmatter(text)
        name = metadata.get("name", md_file.stem)
        category = metadata.get("category", "guide")
        skills[name] = Skill(
            name=name,
            category=category,
            content=body.strip(),
            metadata=metadata,
            path=str(md_file),
        )
    return skills


def get_skill_contents(skills: Dict[str, Skill], categories: Optional[List[str]] = None) -> str:
    """Concatenate skill contents for prompt injection.

    Args:
        skills: loaded skills dict
        categories: filter by category (None = all). Ordered by priority:
                    fundamental, guide, implementation, method, example, fix
    """
    if categories is None:
        categories = ["fundamental", "guide", "implementation", "method", "example", "fix"]

    # Sort: fundamentals first, then by category order
    cat_order = {c: i for i, c in enumerate(categories)}
    sorted_skills = sorted(
        skills.values(),
        key=lambda s: (cat_order.get(s.category, 99), s.name)
    )

    parts = []
    for skill in sorted_skills:
        if skill.category not in categories:
            continue
        parts.append(f"## {skill.name}\n\n{skill.content}")

    return "\n\n---\n\n".join(parts)


def get_skills_for_op(skills: Dict[str, Skill], op_type: str) -> str:
    """Select relevant skills for a given operator type and return formatted string.

    Always includes: fundamental category
    Always includes: patterns_optimization, examples, debugging
    Conditionally includes: operator_guides (contains elementwise/reduce/matmul/attention sections)
    """
    always = ["fundamental", "guide"]  # patterns_optimization + operator_guides = guide
    content = get_skill_contents(skills, categories=always)
    # debugging always included for error recovery
    fix_content = get_skill_contents(skills, categories=["fix"])
    if fix_content:
        content += "\n\n---\n\n" + fix_content
    return content
