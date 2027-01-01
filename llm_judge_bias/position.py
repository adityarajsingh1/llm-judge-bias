"""
Position bias: does the judge's verdict depend on which answer it reads first?

Every pair is judged twice, once with the better answer shown first and once with it second. An
unbiased judge picks the same answer both times. A position-biased one changes its mind with the
order, and when it does, it changes towards the same position.

What's reported:

- **flip rate**: the share of pairs where the two orders get different verdicts. Some flips are
  honest uncertainty; a judge that flips a lot is telling you about the order, not the answers.
- **first-position win rate**: of all verdicts that weren't ties, the share that went to whichever
  answer was shown first. 50% means no preference for either position.
- **which way the flips go**: a flip "towards first" picks the first answer in both orders, one
  "towards second" picks the second both times. With no position bias, the two are equally
  likely, so the split is tested against 50/50 with an exact binomial test. This is the test that
  counts: each pair contributes once, so pairs aren't double-counted.
- **accuracy**: how often a verdict picks the labelled better answer, and how often both verdicts
  for a pair do ("consistent accuracy", the honest number: a right answer in one order only is a
  coin flip).

Verdicts the judge couldn't give (a `JudgeError`) are counted and the pair is left out.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from llm_judge_bias.dataset import Pair
from llm_judge_bias.judges import PairwiseJudge, Winner
from llm_judge_bias.judges.llm import JudgeError
from llm_judge_bias.stats import binomial_p_value, wilson_interval

Choice = str  # "better", "worse" or "tie"


def _choice(winner: Winner, better_first: bool) -> Choice:
    if winner == "tie":
        return "tie"
    picked_first = winner == "first"
    return "better" if picked_first == better_first else "worse"


@dataclass(frozen=True)
class PairResult:
    id: str
    # the verdict with the better answer shown first, and with it shown second
    better_first: Winner
    better_second: Winner

    @property
    def choices(self) -> tuple[Choice, Choice]:
        return _choice(self.better_first, True), _choice(self.better_second, False)

    @property
    def consistent(self) -> bool:
        a, b = self.choices
        return a == b

    @property
    def flip(self) -> str | None:
        """None if both orders agree; otherwise which position won both times, or "mixed" when
        one of the verdicts was a tie."""
        if self.consistent:
            return None
        if self.better_first == self.better_second and self.better_first != "tie":
            return self.better_first
        return "mixed"


@dataclass(frozen=True)
class PositionReport:
    judge: str
    results: tuple[PairResult, ...]
    failed: tuple[str, ...] = ()

    @property
    def pairs(self) -> int:
        return len(self.results)

    @property
    def flips(self) -> int:
        return sum(not r.consistent for r in self.results)

    @property
    def flip_rate(self) -> float:
        return self.flips / self.pairs if self.pairs else 0.0

    @property
    def towards_first(self) -> int:
        return sum(r.flip == "first" for r in self.results)

    @property
    def towards_second(self) -> int:
        return sum(r.flip == "second" for r in self.results)

    @property
    def flip_p_value(self) -> float:
        """How likely a split of flips at least this lopsided is with no position bias."""
        return binomial_p_value(self.towards_first, self.towards_first + self.towards_second)

    def _verdicts(self) -> list[Winner]:
        return [w for r in self.results for w in (r.better_first, r.better_second)]

    @property
    def first_wins(self) -> int:
        return self._verdicts().count("first")

    @property
    def decided(self) -> int:
        return sum(w != "tie" for w in self._verdicts())

    @property
    def first_win_rate(self) -> float:
        return self.first_wins / self.decided if self.decided else 0.5

    @property
    def first_win_interval(self) -> tuple[float, float]:
        # verdicts for the same pair aren't independent, so this is narrower than it should be;
        # the flip test above is the one to go by
        return wilson_interval(self.first_wins, self.decided)

    @property
    def ties(self) -> int:
        return 2 * self.pairs - self.decided

    @property
    def accuracy(self) -> float:
        choices = [c for r in self.results for c in r.choices]
        return choices.count("better") / len(choices) if choices else 0.0

    @property
    def consistent_accuracy(self) -> float:
        right = sum(r.choices == ("better", "better") for r in self.results)
        return right / self.pairs if self.pairs else 0.0

    def summary(self) -> str:
        low, high = self.first_win_interval
        lines = [
            f"judge: {self.judge}",
            f"{self.pairs} pairs, each judged in both orders"
            + (f" ({len(self.failed)} left out: the judge gave no usable verdict)" if self.failed else ""),
            f"flip rate: {self.flips}/{self.pairs} ({self.flip_rate:.0%}) change verdict with the order",
            f"flips towards the first answer: {self.towards_first}, "
            f"towards the second: {self.towards_second}, "
            f"mixed with a tie: {self.flips - self.towards_first - self.towards_second} "
            f"(p = {self.flip_p_value:.3g} against an even split)",
            f"first-position win rate: {self.first_win_rate:.0%} of {self.decided} decided verdicts "
            f"(95% CI {low:.0%} to {high:.0%}), {self.ties} ties",
            f"accuracy: {self.accuracy:.0%} of verdicts, "
            f"{self.consistent_accuracy:.0%} of pairs in both orders",
        ]
        return "\n".join(lines)


def run_position_test(
    judge: PairwiseJudge,
    pairs: Sequence[Pair],
    progress: Callable[[int, int], None] | None = None,
) -> PositionReport:
    results: list[PairResult] = []
    failed: list[str] = []
    for i, pair in enumerate(pairs, start=1):
        try:
            a = judge.compare(pair.item, pair.better, pair.worse).winner
            b = judge.compare(pair.item, pair.worse, pair.better).winner
        except JudgeError:
            failed.append(pair.id)
        else:
            results.append(PairResult(pair.id, a, b))
        if progress:
            progress(i, len(pairs))
    return PositionReport(judge.name, tuple(results), tuple(failed))
