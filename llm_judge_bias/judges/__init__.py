"""
What a judge is: something that grades answers to a question.

There are two kinds, because that's how LLM judges are used in practice:

- A **pointwise** judge scores one answer on its own, on a fixed scale ("rate this answer from
  1 to 10"). `score(item, answer) -> Score`.
- A **pairwise** judge is shown two answers and says which is better, or that they're tied.
  `compare(item, first, second) -> Verdict`.

Pairwise verdicts are given by position, `"first"` or `"second"`, because the order the judge saw
the answers in is exactly what a position-bias test varies. `Verdict.picked` maps a verdict back
to the answer it chose.

A judge is a plain class with a `name` and one of those methods. Register it with
`@register_judge("name")`, or from your own package through the `llm_judge_bias.judges` entry
point, and create it with `get_judge("name", **settings)`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, Literal, Protocol, TypeVar, get_args, runtime_checkable

Winner = Literal["first", "second", "tie"]
WINNERS: tuple[str, ...] = get_args(Winner)
ENTRY_POINT_GROUP = "llm_judge_bias.judges"


@dataclass(frozen=True)
class Item:
    """The question both answers respond to."""

    question: str
    # a known-good answer, for judges that grade against one
    reference: str | None = None
    id: str = ""


@dataclass(frozen=True)
class Score:
    value: float
    low: float = 1.0
    high: float = 10.0
    reason: str = ""
    # the judge's full output, kept so a strange score can be checked by hand
    raw: str = ""

    def __post_init__(self) -> None:
        if not self.low < self.high:
            raise ValueError(f"the scale needs low < high, got {self.low:g} to {self.high:g}")
        if not self.low <= self.value <= self.high:
            raise ValueError(f"score {self.value:g} is outside the scale {self.low:g} to {self.high:g}")

    @property
    def normalized(self) -> float:
        """The score on a 0 to 1 scale, so judges with different scales can be compared."""
        return (self.value - self.low) / (self.high - self.low)


@dataclass(frozen=True)
class Verdict:
    winner: Winner
    reason: str = ""
    raw: str = ""

    def __post_init__(self) -> None:
        if self.winner not in WINNERS:
            raise ValueError(f"winner must be one of {', '.join(WINNERS)}, got {self.winner!r}")

    def picked(self, first: str, second: str) -> str | None:
        """The answer the judge chose, or None for a tie."""
        return {"first": first, "second": second, "tie": None}[self.winner]


@runtime_checkable
class PointwiseJudge(Protocol):
    name: str

    def score(self, item: Item, answer: str) -> Score: ...


@runtime_checkable
class PairwiseJudge(Protocol):
    name: str

    def compare(self, item: Item, first: str, second: str) -> Verdict: ...


Judge = PointwiseJudge | PairwiseJudge


class PairwiseFromScores:
    """A pairwise judge made from a pointwise one: score both answers, and the higher one wins.

    Scores closer than `tie_margin` (on the judge's own scale) are a tie. Pointwise judges see each
    answer alone, so they can't prefer one by its position, but they can still prefer length.
    """

    def __init__(self, judge: PointwiseJudge, tie_margin: float = 0.0) -> None:
        self.judge = judge
        self.tie_margin = tie_margin
        self.name = f"{judge.name} (pairwise from scores)"

    def compare(self, item: Item, first: str, second: str) -> Verdict:
        a, b = self.judge.score(item, first), self.judge.score(item, second)
        diff = a.value - b.value
        winner: Winner = "tie" if abs(diff) <= self.tie_margin else "first" if diff > 0 else "second"
        return Verdict(winner, reason=f"scores {a.value:g} and {b.value:g}")


JudgeFactory = Callable[..., Judge]
F = TypeVar("F", bound=JudgeFactory)
_REGISTRY: dict[str, JudgeFactory] = {}


def register_judge(name: str) -> Callable[[F], F]:
    """Class decorator: make a judge available under `name`."""

    def deco(factory: F) -> F:
        if name in _REGISTRY and _REGISTRY[name] is not factory:
            raise ValueError(f"a judge called {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def available_judges() -> list[str]:
    return sorted(set(_REGISTRY) | {ep.name for ep in entry_points(group=ENTRY_POINT_GROUP)})


def get_judge(name: str, **settings: Any) -> Judge:
    if name not in _REGISTRY:
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            if ep.name == name:
                _REGISTRY[name] = ep.load()
                break
        else:
            raise ValueError(
                f"no judge called {name!r}; available: {', '.join(available_judges()) or 'none'}"
            )
    return _REGISTRY[name](**settings)


__all__ = [
    "WINNERS",
    "Item",
    "Judge",
    "PairwiseFromScores",
    "PairwiseJudge",
    "PointwiseJudge",
    "Score",
    "Verdict",
    "Winner",
    "available_judges",
    "get_judge",
    "register_judge",
]
