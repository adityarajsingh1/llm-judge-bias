"""
The LLM side: what a request to a model and its answer look like, and the interface a provider
implements.

LLM judges are prompts sent to a model, so a judge talks to a provider rather than to an API
directly. A provider is anything with a `name` and a `complete(request) -> Completion` method::

    @register("my-provider")
    class MyProvider:
        name = "my-provider"

        def complete(self, request: Request) -> Completion: ...

Register it with `@register("name")`, or from your own package through the
`llm_judge_bias.providers` entry point, and create it with `get_provider("name", **settings)`.
`FakeLLM` in `llm_judge_bias.providers.fake` answers locally, for tests and examples.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

Role = Literal["system", "user", "assistant"]
ENTRY_POINT_GROUP = "llm_judge_bias.providers"


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class Request:
    messages: tuple[Message, ...]
    model: str = "default"
    # judges should be as repeatable as the API allows, so 0 unless a test says otherwise
    temperature: float = 0.0
    max_tokens: int | None = None

    @classmethod
    def prompt(cls, text: str, system: str | None = None, **kwargs: Any) -> Request:
        messages = [Message("system", system)] if system else []
        return cls((*messages, Message("user", text)), **kwargs)

    @property
    def text(self) -> str:
        """The last user message."""
        return next((m.content for m in reversed(self.messages) if m.role == "user"), "")


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class ProviderError(RuntimeError):
    pass


@runtime_checkable
class Provider(Protocol):
    name: str

    def complete(self, request: Request) -> Completion: ...


ProviderFactory = Callable[..., Provider]
F = TypeVar("F", bound=ProviderFactory)
_REGISTRY: dict[str, ProviderFactory] = {}


def register(name: str) -> Callable[[F], F]:
    """Class decorator: make a provider available under `name`."""

    def deco(factory: F) -> F:
        if name in _REGISTRY and _REGISTRY[name] is not factory:
            raise ValueError(f"a provider called {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def _load_builtins() -> None:
    from llm_judge_bias.providers import fake  # noqa: F401


def available() -> list[str]:
    _load_builtins()
    return sorted(set(_REGISTRY) | {ep.name for ep in entry_points(group=ENTRY_POINT_GROUP)})


def get_provider(name: str, **settings: Any) -> Provider:
    _load_builtins()
    if name not in _REGISTRY:
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            if ep.name == name:
                _REGISTRY[name] = ep.load()
                break
        else:
            raise ValueError(f"no provider called {name!r}; available: {', '.join(available())}")
    return _REGISTRY[name](**settings)


def count_tokens(text: str) -> int:
    """A rough token count (about four characters a token), for when a provider doesn't say."""
    return max(1, round(len(text) / 4)) if text else 0


__all__ = [
    "Completion",
    "Message",
    "Provider",
    "ProviderError",
    "Request",
    "available",
    "count_tokens",
    "get_provider",
    "register",
]
