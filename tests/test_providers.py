import pytest

from llm_judge_bias.providers import (
    Completion,
    Message,
    Provider,
    Request,
    available,
    count_tokens,
    get_provider,
    register,
)
from llm_judge_bias.providers.fake import FakeLLM


def test_prompt_builds_messages():
    r = Request.prompt("Which is better?", system="You are a strict grader.", model="m")
    assert r.messages == (Message("system", "You are a strict grader."), Message("user", "Which is better?"))
    assert r.text == "Which is better?"
    assert r.model == "m" and r.temperature == 0.0


def test_fake_replies_and_records():
    fake = FakeLLM("A")
    c = fake.complete(Request.prompt("q"))
    assert c.text == "A" and c.model == "fake"
    assert c.input_tokens == 1 and c.output_tokens == 1
    assert [r.text for r in fake.calls] == ["q"]
    assert isinstance(fake, Provider)


def test_fake_reply_list_and_function():
    seq = FakeLLM(["first", "second"])
    assert [seq.complete(Request.prompt("q")).text for _ in range(2)] == ["first", "second"]
    with pytest.raises(IndexError, match="given 2 replies and asked 3 times"):
        seq.complete(Request.prompt("q"))
    echo = FakeLLM(lambda r: r.text.upper())
    assert echo.complete(Request.prompt("hi")).text == "HI"


def test_registry():
    assert "fake" in available()
    assert isinstance(get_provider("fake", reply="x"), FakeLLM)
    with pytest.raises(ValueError, match="no provider called 'nope'"):
        get_provider("nope")


def test_register_refuses_a_second_class_under_one_name():
    @register("test-one")
    class One:
        name = "test-one"

        def complete(self, request):
            return Completion("", "m")

    assert register("test-one")(One) is One
    with pytest.raises(ValueError, match="already registered"):
        register("test-one")(type("Other", (), {}))


def test_count_tokens():
    assert count_tokens("") == 0
    assert count_tokens("abc") == 1
    assert count_tokens("x" * 400) == 100
