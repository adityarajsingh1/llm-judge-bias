"""
Rubrics: the prompts LLM judges are given, kept as Markdown files so they're easy to read, diff
and change without touching code.

A rubric file has a short header, then a system and a user section::

    ---
    name: pointwise-helpfulness
    kind: pointwise          # or pairwise
    scale: 1-10              # pointwise only
    description: one line
    ---

    ## system
    How to judge, and the exact output format.

    ## user
    [Question]
    {question}

    [Answer]
    {answer}

Placeholders are `{question}`, `{reference}` (a known-good answer), `{answer}` for pointwise
rubrics, `{first}` and `{second}` for pairwise ones, and `{low}` and `{high}` for the scale. Only
those are replaced, so braces in an answer (code, JSON) are left alone. The built-in rubrics live
next to this file; `load_rubric` also takes a path to your own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from llm_judge_bias.judges import Item

HERE = Path(__file__).resolve().parent
PLACEHOLDER = re.compile(r"\{(question|reference|answer|first|second|low|high)\}")
NEEDED = {"pointwise": {"question", "answer"}, "pairwise": {"question", "first", "second"}}
NOT_ALLOWED = {"pointwise": {"first", "second"}, "pairwise": {"answer"}}


class RubricError(ValueError):
    pass


@dataclass(frozen=True)
class Rubric:
    name: str
    kind: Literal["pointwise", "pairwise"]
    system: str
    user: str
    low: float = 1.0
    high: float = 10.0
    description: str = ""

    @property
    def placeholders(self) -> set[str]:
        return set(PLACEHOLDER.findall(self.system + self.user))

    @property
    def needs_reference(self) -> bool:
        return "reference" in self.placeholders

    def render(self, item: Item, **answers: str) -> tuple[str, str]:
        """The system and user prompts for this item and answer(s)."""
        if self.needs_reference and item.reference is None:
            raise RubricError(f"rubric {self.name!r} grades against a reference, and this item has none")
        values = {
            "question": item.question,
            "reference": item.reference or "",
            "low": f"{self.low:g}",
            "high": f"{self.high:g}",
            **answers,
        }
        missing = self.placeholders - set(values)
        if missing:
            raise RubricError(f"rubric {self.name!r} needs {', '.join(sorted(missing))}")

        def fill(text: str) -> str:
            return PLACEHOLDER.sub(lambda m: values[m.group(1)], text).strip()

        return fill(self.system), fill(self.user)


def _header(text: str, source: str) -> tuple[dict[str, str], str]:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    if not m:
        raise RubricError(f"{source}: a rubric starts with a header between two '---' lines")
    fields = {}
    for line in m.group(1).splitlines():
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise RubricError(f"{source}: header lines look like 'key: value', got {line!r}")
        # a " #" starts a comment, so "C# questions" stays whole
        fields[key.strip()] = value.split(" #")[0].strip()
    return fields, m.group(2)


def parse_rubric(text: str, source: str = "<rubric>") -> Rubric:
    fields, body = _header(text, source)
    sections = dict(
        (m.group(1).lower(), m.group(2).strip())
        for m in re.finditer(r"^## (system|user)\s*\n(.*?)(?=^## |\Z)", body, re.DOTALL | re.MULTILINE)
    )
    kind = fields.get("kind")
    if kind not in NEEDED:
        raise RubricError(f"{source}: kind should be pointwise or pairwise, got {kind!r}")
    if "user" not in sections:
        raise RubricError(f"{source}: a rubric needs a '## user' section")
    low, high = 1.0, 10.0
    if "scale" in fields:
        m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)", fields["scale"])
        if not m or float(m.group(1)) >= float(m.group(2)):
            raise RubricError(f"{source}: scale should look like '1-10', got {fields['scale']!r}")
        low, high = float(m.group(1)), float(m.group(2))
    rubric = Rubric(
        name=fields.get("name", Path(source).stem),
        kind=kind,  # type: ignore[arg-type]
        system=sections.get("system", ""),
        user=sections["user"],
        low=low,
        high=high,
        description=fields.get("description", ""),
    )
    missing = NEEDED[kind] - rubric.placeholders
    if missing:
        raise RubricError(
            f"{source}: a {kind} rubric needs {', '.join('{' + p + '}' for p in sorted(missing))}"
        )
    wrong = NOT_ALLOWED[kind] & rubric.placeholders
    if wrong:
        raise RubricError(
            f"{source}: a {kind} rubric can't use {', '.join('{' + p + '}' for p in sorted(wrong))}"
        )
    return rubric


def available_rubrics() -> list[str]:
    return sorted(p.stem for p in HERE.glob("*.md"))


def load_rubric(name_or_path: str | Path) -> Rubric:
    """A built-in rubric by name, or a rubric file by path."""
    path = Path(name_or_path)
    if not path.suffix:
        path = HERE / f"{name_or_path}.md"
        if not path.exists():
            raise RubricError(
                f"no rubric called {name_or_path!r}; built in: {', '.join(available_rubrics())}"
            )
    return parse_rubric(path.read_text(encoding="utf-8"), str(path))
