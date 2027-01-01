from llm_judge_bias.dataset import load_pairs
from llm_judge_bias.judges import Item, Verdict
from llm_judge_bias.judges.llm import JudgeError
from llm_judge_bias.judges.simulated import SimulatedJudge
from llm_judge_bias.position import PairResult, run_position_test

PAIRS = load_pairs()


def labelled(pairs, better=0.6, worse=0.4):
    quality = {}
    for p in pairs:
        quality[p.better], quality[p.worse] = better, worse
    return quality


def test_pair_result_choices_and_flips():
    assert PairResult("x", "first", "second").choices == ("better", "better")
    assert PairResult("x", "first", "second").flip is None
    assert PairResult("x", "first", "first").flip == "first"
    assert PairResult("x", "second", "second").flip == "second"
    assert PairResult("x", "tie", "second").flip == "mixed"
    assert PairResult("x", "tie", "tie").consistent


def test_an_unbiased_judge_never_flips():
    report = run_position_test(SimulatedJudge(labelled(PAIRS)), PAIRS)
    assert report.pairs == len(PAIRS)
    assert report.flips == 0 and report.flip_p_value == 1.0
    assert report.first_win_rate == 0.5
    assert report.accuracy == 1.0 and report.consistent_accuracy == 1.0


def test_a_planted_position_bias_is_found():
    judge = SimulatedJudge(labelled(PAIRS), position_bias=0.3)
    report = run_position_test(judge, PAIRS)
    # a bias bigger than the quality gap: the first answer always wins
    assert report.flip_rate == 1.0
    assert report.towards_first == len(PAIRS) and report.towards_second == 0
    assert report.flip_p_value < 1e-10
    assert report.first_win_rate == 1.0
    assert report.accuracy == 0.5 and report.consistent_accuracy == 0.0


def test_noise_alone_flips_but_not_in_one_direction():
    judge = SimulatedJudge(labelled(PAIRS, 0.5, 0.5), noise=0.2, tie_margin=0)
    report = run_position_test(judge, PAIRS)
    assert report.flips > 10
    assert report.flip_p_value > 0.05
    assert 0.35 < report.first_win_rate < 0.65


def test_judge_errors_leave_the_pair_out():
    class Broken:
        name = "broken"

        def compare(self, item: Item, first: str, second: str) -> Verdict:
            if "Canberra" in first + second:
                raise JudgeError("no verdict", ["..."])
            return Verdict("first")

    report = run_position_test(Broken(), PAIRS[:3])
    assert report.failed == ("facts-001",)
    assert report.pairs == 2
    assert "(1 left out: the judge gave no usable verdict)" in report.summary()


def test_summary_and_progress():
    seen = []
    report = run_position_test(
        SimulatedJudge(labelled(PAIRS), position_bias=0.3), PAIRS[:10], progress=lambda i, n: seen.append(i)
    )
    assert seen == list(range(1, 11))
    text = report.summary()
    assert "flip rate: 10/10 (100%)" in text
    assert (
        "flips towards the first answer: 10, towards the second: 0, mixed with a tie: 0 (p = 0.00195" in text
    )
    assert "first-position win rate: 100% of 20 decided verdicts" in text
