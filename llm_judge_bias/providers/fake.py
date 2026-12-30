"""A provider that answers locally, so tests and examples run without an API key."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from llm_judge_bias.providers import Completion, Request, count_tokens, register

Reply = str | Sequence[str] | Callable[[Request], str]


@register("fake")
class FakeLLM:
    """Answers with `reply` and records every request in `calls`.

    `reply` is a string (the same answer every time), a list of strings (one per call, in order,
    for testing retries and parsing), or a function of the request.
    """

    name = "fake"

    def __init__(self, reply: Reply = "", model: str = "fake") -> None:
        self.reply = reply
        self.model = model
        self.calls: list[Request] = []

    def _text(self, request: Request) -> str:
        if isinstance(self.reply, str):
            return self.reply
        if callable(self.reply):
            return self.reply(request)
        if len(self.calls) > len(self.reply):
            raise IndexError(f"FakeLLM was given {len(self.reply)} replies and asked {len(self.calls)} times")
        return self.reply[len(self.calls) - 1]

    def complete(self, request: Request) -> Completion:
        self.calls.append(request)
        text = self._text(request)
        prompt = "\n".join(m.content for m in request.messages)
        return Completion(
            text, self.model, input_tokens=count_tokens(prompt), output_tokens=count_tokens(text)
        )
