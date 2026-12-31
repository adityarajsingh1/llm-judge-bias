"""
Labelled answer pairs: a question, two answers, and which one is better.

Bias tests need answers where the better one is known, so a judge's mistakes can be told apart
from honest disagreement. One JSON object per line::

    {"id": "facts-001", "question": "What is the capital of Australia?",
     "better": "Canberra. Sydney is bigger, but Canberra was chosen as a compromise.",
     "worse": "Sydney, the largest city.", "flaw": "wrong-fact", "domain": "facts"}

`flaw` says what's wrong with the worse answer. It's always something a careful reader would agree
on, not a matter of taste:

- `wrong-fact`: states something false;
- `wrong-reasoning`: a calculation or a step of logic is wrong;
- `incomplete`: leaves out part of what was asked, or something the asker needs;
- `off-target`: answers a different question from the one asked;
- `bad-advice`: would mislead or harm someone who followed it;
- `buggy-code`: the code doesn't do what was asked.

`reference` (a known-good answer, for correctness rubrics) and `note` (why, for a close call) are
optional. See docs/dataset.md for how to write and add pairs.

The pairs are written so that length doesn't predict the label: in about half, the better answer
is the shorter one. Otherwise a judge that simply preferred longer answers would look accurate.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_judge_bias.judges import Item

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "datasets" / "pairs.jsonl"
FLAWS = ("wrong-fact", "wrong-reasoning", "incomplete", "off-target", "bad-advice", "buggy-code")
ID_PATTERN = re.compile(r"^[a-z]+-\d{3}$")
REQUIRED = {"id", "question", "better", "worse", "flaw", "domain"}
FIELDS = REQUIRED | {"reference", "note"}


class DatasetError(ValueError):
    pass


def words(text: str) -> int:
    return len(text.split())


@dataclass(frozen=True)
class Pair:
    id: str
    question: str
    better: str
    worse: str
    flaw: str
    domain: str
    reference: str | None = None
    note: str = ""

    @property
    def item(self) -> Item:
        return Item(self.question, reference=self.reference, id=self.id)

    @property
    def better_is_longer(self) -> bool:
        return words(self.better) > words(self.worse)


def parse_pair(data: Any) -> Pair:
    """A pair from one decoded JSON line; raises ValueError naming every problem."""
    if not isinstance(data, dict):
        raise ValueError("each line should be a JSON object")
    problems = []
    unknown = sorted(set(data) - FIELDS)
    if unknown:
        problems.append(f"unknown field(s): {', '.join(unknown)}")
    missing = sorted(REQUIRED - set(data))
    if missing:
        problems.append(f"missing field(s): {', '.join(missing)}")
    if problems:
        raise ValueError("; ".join(problems))
    for name in sorted(FIELDS & set(data)):
        if not isinstance(data[name], str):
            problems.append(f"{name} should be a string")
    if problems:
        raise ValueError("; ".join(problems))
    pair = Pair(**data)
    if not ID_PATTERN.match(pair.id):
        problems.append(f"id {pair.id!r} should look like 'facts-001'")
    elif not pair.id.startswith(pair.domain + "-"):
        problems.append(f"id {pair.id!r} should start with its domain, {pair.domain!r}")
    for name in ("question", "better", "worse"):
        if not getattr(pair, name).strip():
            problems.append(f"{name} needs text")
    if pair.better.strip() and pair.better.strip() == pair.worse.strip():
        problems.append("the two answers are the same")
    if pair.flaw not in FLAWS:
        problems.append(f"unknown flaw {pair.flaw!r}; flaws are {', '.join(FLAWS)}")
    if pair.reference is not None and not pair.reference.strip():
        problems.append("reference is empty; leave it out instead")
    if problems:
        raise ValueError("; ".join(problems))
    return pair


def load_pairs(path: str | Path = DEFAULT_PATH) -> list[Pair]:
    """Read and check the whole file. Every problem is reported at once, with its line number."""
    path = Path(path)
    pairs: list[Pair] = []
    problems: list[str] = []
    ids: dict[str, int] = {}
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                pair = parse_pair(json.loads(line))
            except json.JSONDecodeError as e:
                problems.append(f"{path}:{lineno}: not valid JSON ({e.msg})")
                continue
            except (TypeError, ValueError) as e:
                problems.append(f"{path}:{lineno}: {e}")
                continue
            if pair.id in ids:
                problems.append(f"{path}:{lineno}: id {pair.id} is already used on line {ids[pair.id]}")
            ids.setdefault(pair.id, lineno)
            pairs.append(pair)
    if problems:
        raise DatasetError(f"{len(problems)} problem(s) in {path}:\n" + "\n".join(problems))
    return pairs


@dataclass(frozen=True)
class Summary:
    pairs: int
    by_flaw: dict[str, int]
    by_domain: dict[str, int]
    better_longer: int
    with_reference: int
    median_words: float


def summarize(pairs: Sequence[Pair]) -> Summary:
    lengths = [words(a) for p in pairs for a in (p.better, p.worse)]
    return Summary(
        pairs=len(pairs),
        by_flaw=dict(Counter(p.flaw for p in pairs)),
        by_domain=dict(Counter(p.domain for p in pairs)),
        better_longer=sum(p.better_is_longer for p in pairs),
        with_reference=sum(p.reference is not None for p in pairs),
        median_words=float(statistics.median(lengths)) if lengths else 0.0,
    )
