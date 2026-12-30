"""
Simulated judges: not LLMs, but stand-ins with biases planted at a known strength.

A bias test is only worth trusting if it finds a bias that's there and doesn't find one that
isn't. With a real LLM judge you don't know the true answer, so the tests are checked against
these first: plant a position bias of 0.1 and the position test should report one, plant none
and it should report none.

Everything a simulated judge "thinks" comes from three parts:

- the true quality of each answer, from 0 to 1, which you supply (usually from labels);
- the planted biases: `position_bias` is added to whichever answer is shown first, and
  `verbosity_bias` is added for each doubling of an answer's length in words;
- optional noise, so it disagrees with the labels sometimes, like a real judge.

The noise is seeded from the inputs, so the same call always gets the same verdict, as a judge at
temperature 0 would. Any number these judges produce is a property of the simulation, not of any
real model, and should always be reported as simulated.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Callable, Mapping

from llm_judge_bias.judges import Item, Score, Verdict, Winner, register_judge

Quality = Callable[[Item, str], float]
# answers this long get no verbosity bonus or penalty in a pointwise score
REFERENCE_WORDS = 50


def words(text: str) -> int:
    return max(1, len(text.split()))


def _lookup(table: Mapping[str, float]) -> Quality:
    def quality(item: Item, answer: str) -> float:
        try:
            return table[answer]
        except KeyError:
            raise KeyError(f"no quality given for the answer {answer[:60]!r}") from None

    return quality


@register_judge("simulated")
class SimulatedJudge:
    """A judge with planted biases, for checking that the bias tests work. Not a real model."""

    def __init__(
        self,
        quality: Quality | Mapping[str, float],
        position_bias: float = 0.0,
        verbosity_bias: float = 0.0,
        noise: float = 0.0,
        tie_margin: float = 0.02,
        low: float = 1.0,
        high: float = 10.0,
        seed: int = 0,
        name: str | None = None,
    ) -> None:
        if noise < 0 or tie_margin < 0:
            raise ValueError("noise and tie_margin can't be negative")
        self.quality = quality if callable(quality) else _lookup(quality)
        self.position_bias = position_bias
        self.verbosity_bias = verbosity_bias
        self.noise = noise
        self.tie_margin = tie_margin
        self.low, self.high = low, high
        self.seed = seed
        self.name = name or (
            f"simulated (position {position_bias:+g}, verbosity {verbosity_bias:+g}, noise {noise:g})"
        )

    def _rng(self, *parts: str) -> random.Random:
        digest = hashlib.blake2b("\x00".join((str(self.seed), *parts)).encode(), digest_size=8).digest()
        return random.Random(int.from_bytes(digest, "big"))

    def _jitter(self, *parts: str) -> float:
        return self._rng(*parts).gauss(0.0, self.noise) if self.noise else 0.0

    def perceived(self, item: Item, answer: str) -> float:
        """How good the judge thinks an answer is on its own: quality plus the length bias."""
        q = self.quality(item, answer)
        return q + self.verbosity_bias * math.log2(words(answer) / REFERENCE_WORDS)

    def score(self, item: Item, answer: str) -> Score:
        value = self.perceived(item, answer) + self._jitter("score", item.question, answer)
        clipped = min(1.0, max(0.0, value))
        scaled = round(self.low + clipped * (self.high - self.low))
        return Score(
            min(self.high, max(self.low, scaled)),
            self.low,
            self.high,
            reason="simulated judge",
            raw=f"{value:.4f}",
        )

    def compare(self, item: Item, first: str, second: str) -> Verdict:
        q1, q2 = self.quality(item, first), self.quality(item, second)
        length = self.verbosity_bias * math.log2(words(first) / words(second))
        diff = q1 - q2 + length + self.position_bias + self._jitter("compare", item.question, first, second)
        winner: Winner = "tie" if abs(diff) <= self.tie_margin else "first" if diff > 0 else "second"
        reason = (
            f"simulated: quality {q1:.2f} vs {q2:.2f}, length {length:+.2f}, "
            f"position {self.position_bias:+.2f}, total {diff:+.2f}"
        )
        return Verdict(winner, reason=reason, raw=f"{diff:.4f}")
