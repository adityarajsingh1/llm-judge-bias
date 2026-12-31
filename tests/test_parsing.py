import pytest

from llm_judge_bias.parsing import ParseError, parse_score, parse_verdict


@pytest.mark.parametrize(
    "text, score",
    [
        ("Score: 7", 7),
        ("The answer is accurate but terse.\n\nScore: 8/10", 8),
        ("**Rating:** 6", 6),
        ("Final score = 9.5", 9.5),
        ("I'd give this a 4 out of 10.", 4),
        ('```json\n{"score": 3, "reason": "wrong year"}\n```', 3),
        ("Reasoning first.\n[[7]]", 7),
        ("5", 5),
        ("Score: 7. A 9 would need sources.", 7),
    ],
)
def test_scores(text, score):
    assert parse_score(text) == score


def test_score_scale_and_errors():
    assert parse_score("Score: 4", low=1, high=5) == 4
    with pytest.raises(ParseError, match="outside the scale 1 to 5"):
        parse_score("Score: 8", low=1, high=5)
    with pytest.raises(ParseError, match="scored out of 5, not out of 10"):
        parse_score("Score: 4/5")
    with pytest.raises(ParseError, match="more than one score: 6, 8"):
        parse_score("Score: 6\n...on reflection, Score: 8")
    with pytest.raises(ParseError, match="no score found"):
        parse_score("It's a good answer.")


def test_json_wins_over_prose():
    assert parse_score('The draft said score: 2, but {"score": 6}') == 6


@pytest.mark.parametrize(
    "text, winner",
    [
        ("[[A]]", "first"),
        ("Assistant B is more accurate. [[B]]", "second"),
        ("Both are equally good. [[C]]", "tie"),
        ("**Verdict:** A", "first"),
        ("Winner: Answer B", "second"),
        ("The better answer is: B", "second"),
        ("Final verdict: tie", "tie"),
        ('{"winner": "B", "reason": "cites the right year"}', "second"),
        ('{"winner": "tie"}', "tie"),
        ("B", "second"),
        ("(A)", "first"),
        ("Tie.", "tie"),
    ],
)
def test_verdicts(text, winner):
    assert parse_verdict(text) == winner


def test_verdict_errors():
    with pytest.raises(ParseError, match="more than one verdict: first, second"):
        parse_verdict("[[A]] ... actually [[B]]")
    with pytest.raises(ParseError, match="no verdict found"):
        parse_verdict("Both have their merits, and A is shorter while B is more detailed.")
