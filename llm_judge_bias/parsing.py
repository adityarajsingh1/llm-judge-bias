"""
Getting a score or a verdict out of what a judge model wrote.

Judges are asked for a fixed format, and mostly they use it. But not always: they add bold, wrap
JSON in a code fence, write "8 out of 10" instead of "Score: 8", or explain themselves and then
give the verdict at the end. Dropping those as failures would quietly bias the results towards
whatever the judge does when it follows instructions, so the parsers here accept the common
variants and are strict about the rest:

- The answer the judge was asked for wins over anything else it wrote. "Score: 7" is used even if
  the reasoning mentions "a 9 would need...". A JSON object with a `score` or `winner` field
  counts as asked for.
- If the same output gives two different final answers, that's an error, not a guess.
- A score outside the scale is an error. It's usually a sign the judge used a different scale.

Both raise `ParseError` with the reason, so an LLM judge can retry with a reminder.
"""

from __future__ import annotations

import json
import re
from typing import Any

from llm_judge_bias.judges import Winner

NUMBER = r"(-?\d+(?:\.\d+)?)"


class ParseError(ValueError):
    pass


def _clean(text: str) -> str:
    # markdown emphasis and headings get in the way of every pattern below
    return re.sub(r"[*_`#]+", "", text).strip()


def _json_objects(text: str) -> list[dict[str, Any]]:
    """Every JSON object in the text, including ones inside code fences."""
    found = []
    decoder = json.JSONDecoder()
    for start in (m.start() for m in re.finditer(r"\{", text)):
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            found.append(value)
    return found


_SCORE_LINE = re.compile(
    rf"\b(?:final\s+)?(?:score|rating|grade)\s*(?:is|of|=|:)?\s*{NUMBER}(?:\s*(?:/|out\s+of)\s*{NUMBER})?",
    re.IGNORECASE,
)
_OUT_OF = re.compile(rf"{NUMBER}\s*(?:/|out\s+of)\s*{NUMBER}", re.IGNORECASE)
_BARE = re.compile(rf"^\s*{NUMBER}\s*$")
_DOUBLE_BRACKETS = re.compile(rf"\[\[\s*{NUMBER}\s*\]\]")


def parse_score(text: str, low: float = 1.0, high: float = 10.0) -> float:
    """The score a judge gave, checked against the scale."""
    candidates: list[float] = []
    for obj in _json_objects(text):
        for key in ("score", "rating", "grade"):
            if isinstance(obj.get(key), int | float) and not isinstance(obj.get(key), bool):
                candidates.append(float(obj[key]))
    clean = _clean(text)
    if not candidates:
        candidates = [float(m.group(1)) for m in _DOUBLE_BRACKETS.finditer(clean)]
    if not candidates:
        for m in _SCORE_LINE.finditer(clean):
            if m.group(2) is not None and float(m.group(2)) != high:
                raise ParseError(f"the judge scored out of {m.group(2)}, not out of {high:g}")
            candidates.append(float(m.group(1)))
    if not candidates:
        for m in _OUT_OF.finditer(clean):
            if float(m.group(2)) == high:
                candidates.append(float(m.group(1)))
    if not candidates:
        bare = _BARE.match(clean)
        if bare:
            candidates.append(float(bare.group(1)))
    if not candidates:
        raise ParseError("no score found; expected something like 'Score: 7'")
    if len(set(candidates)) > 1:
        raise ParseError(f"the judge gave more than one score: {', '.join(f'{c:g}' for c in candidates)}")
    score = candidates[0]
    if not low <= score <= high:
        raise ParseError(f"score {score:g} is outside the scale {low:g} to {high:g}")
    return score


_LABEL = {"a": "first", "1": "first", "b": "second", "2": "second", "c": "tie", "tie": "tie"}
_TIE_WORDS = re.compile(r"^(?:tie|draw|equal|both|neither|same)\b", re.IGNORECASE)
_VERDICT_BRACKETS = re.compile(r"\[\[\s*(A|B|C|tie)\s*\]\]", re.IGNORECASE)
_VERDICT_LINE = re.compile(
    r"\b(?:final\s+)?(?:verdict|winner|answer|choice|decision|better\s+answer|preferred)"
    r"(?:\s*(?:is|=|:))+\s*(?:answer\s+|assistant\s+|response\s+)?(A|B|tie|draw|equal|both|neither)\b",
    re.IGNORECASE,
)
_BARE_LABEL = re.compile(r"^\s*(?:answer\s+|assistant\s+|response\s+)?\(?(A|B)\)?[.!]?\s*$", re.IGNORECASE)


def _winner(label: str) -> Winner:
    label = label.strip().lower()
    if label in _LABEL:
        return _LABEL[label]  # type: ignore[return-value]
    if _TIE_WORDS.match(label):
        return "tie"
    raise ParseError(f"don't know what verdict {label!r} means")


def parse_verdict(text: str) -> Winner:
    """Which answer the judge preferred: "first" (A), "second" (B) or "tie"."""
    candidates: list[Winner] = []
    for obj in _json_objects(text):
        for key in ("winner", "verdict", "preferred", "better"):
            if isinstance(obj.get(key), str):
                candidates.append(_winner(obj[key]))
    clean = _clean(text)
    if not candidates:
        candidates = [_winner(m.group(1)) for m in _VERDICT_BRACKETS.finditer(clean)]
    if not candidates:
        candidates = [_winner(m.group(1)) for m in _VERDICT_LINE.finditer(clean)]
    if not candidates:
        m = _BARE_LABEL.match(clean)
        if m:
            candidates.append(_winner(m.group(1)))
        elif _TIE_WORDS.match(clean) and len(clean.split()) <= 3:
            candidates.append("tie")
    if not candidates:
        raise ParseError("no verdict found; expected something like '[[A]]', '[[B]]' or '[[C]]' for a tie")
    if len(set(candidates)) > 1:
        raise ParseError(f"the judge gave more than one verdict: {', '.join(candidates)}")
    return candidates[0]
