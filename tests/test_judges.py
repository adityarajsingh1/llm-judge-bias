import pytest

from llm_judge_bias.judges import (
    Item,
    PairwiseFromScores,
    PairwiseJudge,
    PointwiseJudge,
    Score,
    Verdict,
    available_judges,
    get_judge,
    register_judge,
)


class ByLength:
    """Scores an answer by its length, capped at 10: a judge with nothing but verbosity bias."""

    name = "by-length"

    def score(self, item, answer):
        return Score(min(10.0, max(1.0, len(answer) / 10)))


def test_score_scale():
    s = Score(7, low=1, high=10)
    assert s.normalized == pytest.approx(6 / 9)
    assert Score(0.5, low=0, high=1).normalized == 0.5
    with pytest.raises(ValueError, match="outside the scale 1 to 10"):
        Score(11)
    with pytest.raises(ValueError, match="low < high"):
        Score(1, low=5, high=5)


def test_verdict():
    assert Verdict("first").picked("a", "b") == "a"
    assert Verdict("second").picked("a", "b") == "b"
    assert Verdict("tie").picked("a", "b") is None
    with pytest.raises(ValueError, match="winner must be one of first, second, tie"):
        Verdict("A")  # type: ignore[arg-type]


def test_protocols():
    assert isinstance(ByLength(), PointwiseJudge)
    assert not isinstance(ByLength(), PairwiseJudge)
    assert isinstance(PairwiseFromScores(ByLength()), PairwiseJudge)


def test_pairwise_from_scores():
    judge = PairwiseFromScores(ByLength())
    item = Item("What is 2 + 2?")
    short, long = "4", "The answer is 4, because two and two make four."
    assert judge.compare(item, short, long).winner == "second"
    assert judge.compare(item, long, short).winner == "first"
    assert judge.compare(item, short, short).winner == "tie"
    assert judge.compare(item, short, long).reason == "scores 1 and 4.7"
    assert judge.name == "by-length (pairwise from scores)"


def test_tie_margin():
    judge = PairwiseFromScores(ByLength(), tie_margin=1.0)
    assert judge.compare(Item("q"), "x" * 20, "x" * 25).winner == "tie"
    assert judge.compare(Item("q"), "x" * 20, "x" * 35).winner == "second"


def test_registry():
    register_judge("test-by-length")(ByLength)
    assert "test-by-length" in available_judges()
    assert isinstance(get_judge("test-by-length"), ByLength)
    with pytest.raises(ValueError, match="already registered"):
        register_judge("test-by-length")(type("Other", (), {}))
    with pytest.raises(ValueError, match="no judge called 'nope'"):
        get_judge("nope")
