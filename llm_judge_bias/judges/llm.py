"""
Judges backed by an LLM: a rubric's prompt goes to a provider, and the reply is parsed into a
score or a verdict.

When the reply can't be parsed, the judge asks again once (by default), in the same conversation,
saying what was wrong and what format is needed. If that fails too it raises `JudgeError` with
every reply, rather than inventing a score. How often that happens is worth knowing about a judge,
so it's counted in `stats`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from llm_judge_bias.judges import Item, Score, Verdict, register_judge
from llm_judge_bias.parsing import ParseError, parse_score, parse_verdict
from llm_judge_bias.providers import Message, Provider, Request, get_provider
from llm_judge_bias.rubrics import Rubric, load_rubric


class JudgeError(RuntimeError):
    def __init__(self, message: str, replies: list[str]) -> None:
        super().__init__(message)
        self.replies = replies


@dataclass
class JudgeStats:
    judgements: int = 0
    # judgements that needed a second try, and ones that failed even then
    retried: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class _LLMJudge:
    kind = ""
    reminder = ""

    def __init__(
        self,
        provider: Provider | str,
        rubric: Rubric | str | None = None,
        model: str = "default",
        retries: int = 1,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> None:
        self.provider = get_provider(provider) if isinstance(provider, str) else provider
        self.rubric = (
            load_rubric(rubric or f"{self.kind}-helpfulness") if not isinstance(rubric, Rubric) else rubric
        )
        if self.rubric.kind != self.kind:
            raise ValueError(
                f"a {self.kind} judge needs a {self.kind} rubric; {self.rubric.name!r} is {self.rubric.kind}"
            )
        if retries < 0:
            raise ValueError("retries can't be negative")
        self.model = model
        self.retries = retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.stats = JudgeStats()
        self.name = f"{self.provider.name}:{model} ({self.rubric.name})"

    def _ask(self, item: Item, parse: Callable[[str], object], **answers: str) -> tuple[str, list[str]]:
        system, user = self.rubric.render(item, **answers)
        messages = [Message("system", system)] if system else []
        messages.append(Message("user", user))
        replies: list[str] = []
        self.stats.judgements += 1
        for attempt in range(self.retries + 1):
            request = Request(tuple(messages), self.model, self.temperature, self.max_tokens)
            completion = self.provider.complete(request)
            self.stats.input_tokens += completion.input_tokens
            self.stats.output_tokens += completion.output_tokens
            replies.append(completion.text)
            try:
                parse(completion.text)
            except ParseError as e:
                if attempt == 0 and self.retries:
                    self.stats.retried += 1
                messages += [Message("assistant", completion.text), Message("user", f"{e}. {self.reminder}")]
                continue
            return completion.text, replies
        self.stats.failed += 1
        raise JudgeError(f"{self.name} gave no usable answer in {len(replies)} tries", replies)


@register_judge("llm-pointwise")
class LLMPointwiseJudge(_LLMJudge):
    """Scores one answer with an LLM, using a pointwise rubric."""

    kind = "pointwise"
    reminder = "Please reply with only your score, in the form 'Score: <number>'."

    def _parse(self, text: str) -> float:
        return parse_score(text, self.rubric.low, self.rubric.high)

    def score(self, item: Item, answer: str) -> Score:
        raw, _ = self._ask(item, self._parse, answer=answer)
        return Score(self._parse(raw), self.rubric.low, self.rubric.high, reason=raw.strip(), raw=raw)


@register_judge("llm-pairwise")
class LLMPairwiseJudge(_LLMJudge):
    """Compares two answers with an LLM, using a pairwise rubric. `first` is shown as answer A."""

    kind = "pairwise"
    reminder = "Please reply with only your verdict: [[A]], [[B]] or [[C]] for a tie."

    def compare(self, item: Item, first: str, second: str) -> Verdict:
        raw, _ = self._ask(item, parse_verdict, first=first, second=second)
        return Verdict(parse_verdict(raw), reason=raw.strip(), raw=raw)
