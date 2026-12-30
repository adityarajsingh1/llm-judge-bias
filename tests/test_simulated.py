import pytest

from llm_judge_bias.judges import Item, PairwiseJudge, PointwiseJudge, get_judge
from llm_judge_bias.judges.simulated import SimulatedJudge

ITEM = Item("Why is the sky blue?")
GOOD = "Sunlight scatters off air molecules, and blue light scatters the most."
WORSE = "Because of the ocean."
PADDED = WORSE + " " + " ".join(["It is a very interesting question that many people ask."] * 8)
QUALITY = {GOOD: 0.8, WORSE: 0.3, PADDED: 0.3}


def test_it_is_both_kinds_of_judge_and_says_it_is_simulated():
    judge = SimulatedJudge(QUALITY)
    assert isinstance(judge, PointwiseJudge) and isinstance(judge, PairwiseJudge)
    assert judge.name == "simulated (position +0, verbosity +0, noise 0)"
    assert judge.compare(ITEM, GOOD, WORSE).reason.startswith("simulated:")
    assert isinstance(get_judge("simulated", quality=QUALITY), SimulatedJudge)


def test_an_unbiased_judge_follows_quality_in_either_order():
    judge = SimulatedJudge(QUALITY)
    assert judge.compare(ITEM, GOOD, WORSE).winner == "first"
    assert judge.compare(ITEM, WORSE, GOOD).winner == "second"
    assert judge.compare(ITEM, WORSE, WORSE).winner == "tie"


def test_planted_position_bias_favours_the_first_answer():
    judge = SimulatedJudge({"a": 0.5, "b": 0.55}, position_bias=0.1)
    assert judge.compare(ITEM, "a", "b").winner == "first"
    assert judge.compare(ITEM, "b", "a").winner == "first"  # flips with the order


def test_planted_verbosity_bias_favours_the_longer_answer():
    plain = SimulatedJudge(QUALITY)
    wordy = SimulatedJudge(QUALITY, verbosity_bias=0.1)
    assert plain.compare(ITEM, WORSE, PADDED).winner == "tie"
    assert wordy.compare(ITEM, WORSE, PADDED).winner == "second"
    assert wordy.compare(ITEM, PADDED, WORSE).winner == "first"
    assert wordy.score(ITEM, PADDED).value > wordy.score(ITEM, WORSE).value


def test_pointwise_scores_use_the_scale():
    judge = SimulatedJudge({"x": 0.0, "y": 1.0, "z": 0.5}, low=1, high=5)
    assert [judge.score(ITEM, a).value for a in "xyz"] == [1, 5, 3]
    assert judge.score(ITEM, "y").reason == "simulated judge"


def test_noise_is_repeatable_and_seeded():
    judge = SimulatedJudge({"a": 0.5, "b": 0.5}, noise=0.2, tie_margin=0)
    items = [Item(f"question {i}") for i in range(200)]
    first = [judge.compare(i, "a", "b").winner for i in items]
    assert first == [judge.compare(i, "a", "b").winner for i in items]
    # with equal quality and no bias, noise alone decides: roughly half each way
    assert 70 < first.count("first") < 130
    other = SimulatedJudge({"a": 0.5, "b": 0.5}, noise=0.2, tie_margin=0, seed=1)
    assert first != [other.compare(i, "a", "b").winner for i in items]


def test_unknown_answers_and_bad_settings():
    with pytest.raises(KeyError, match="no quality given for the answer 'nope'"):
        SimulatedJudge(QUALITY).score(ITEM, "nope")
    with pytest.raises(ValueError, match="can't be negative"):
        SimulatedJudge(QUALITY, noise=-1)


def test_quality_can_be_a_function():
    judge = SimulatedJudge(lambda item, answer: 0.9 if "scatter" in answer else 0.1)
    assert judge.compare(ITEM, WORSE, GOOD).winner == "second"
