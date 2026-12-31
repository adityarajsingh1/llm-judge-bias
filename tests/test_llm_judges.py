import pytest

from llm_judge_bias.judges import Item, PairwiseJudge, PointwiseJudge, get_judge
from llm_judge_bias.judges.llm import JudgeError, LLMPairwiseJudge, LLMPointwiseJudge
from llm_judge_bias.providers.fake import FakeLLM

ITEM = Item("What is the capital of Australia?", reference="Canberra")


def test_pointwise_judge_prompts_and_parses():
    fake = FakeLLM("Correct and to the point.\nScore: 9")
    judge = LLMPointwiseJudge(fake, model="m")
    score = judge.score(ITEM, "Canberra.")
    assert (score.value, score.low, score.high) == (9, 1, 10)
    assert score.reason == "Correct and to the point.\nScore: 9"
    request = fake.calls[0]
    assert request.model == "m" and request.temperature == 0.0
    assert request.messages[0].role == "system"
    assert request.messages[1].content.endswith("[Answer]\nCanberra.")
    assert judge.name == "fake:m (pointwise-helpfulness)"
    assert isinstance(judge, PointwiseJudge)


def test_pairwise_judge_shows_first_as_a():
    fake = FakeLLM("B names the capital; A names the largest city. [[B]]")
    judge = LLMPairwiseJudge(fake, rubric="pairwise-correctness")
    verdict = judge.compare(ITEM, "Sydney.", "Canberra.")
    assert verdict.winner == "second"
    assert verdict.picked("Sydney.", "Canberra.") == "Canberra."
    assert "[Answer A]\nSydney.\n\n[Answer B]\nCanberra." in fake.calls[0].messages[1].content
    assert isinstance(judge, PairwiseJudge)


def test_an_unreadable_reply_is_retried_with_the_reason():
    fake = FakeLLM(["Both answers have merit.", "[[A]]"])
    judge = LLMPairwiseJudge(fake)
    assert judge.compare(ITEM, "Canberra.", "Sydney.").winner == "first"
    retry = fake.calls[1].messages
    assert retry[-2].role == "assistant" and retry[-2].content == "Both answers have merit."
    assert retry[-1].content.startswith("no verdict found")
    assert retry[-1].content.endswith("Please reply with only your verdict: [[A]], [[B]] or [[C]] for a tie.")
    assert (judge.stats.judgements, judge.stats.retried, judge.stats.failed) == (1, 1, 0)


def test_giving_up_keeps_every_reply():
    judge = LLMPointwiseJudge(FakeLLM(["Good.", "Very good."]))
    with pytest.raises(JudgeError, match="no usable answer in 2 tries") as e:
        judge.score(ITEM, "Canberra.")
    assert e.value.replies == ["Good.", "Very good."]
    assert judge.stats.failed == 1


def test_out_of_scale_scores_are_retried():
    fake = FakeLLM(["Score: 12", "Score: 4"])
    judge = LLMPointwiseJudge(fake, rubric="pointwise-correctness", retries=1)
    assert judge.score(ITEM, "Canberra.").value == 4
    with pytest.raises(JudgeError):
        LLMPointwiseJudge(FakeLLM("Score: 11"), retries=0).score(ITEM, "x")


def test_token_counts_add_up():
    judge = LLMPointwiseJudge(FakeLLM("Score: 5"))
    judge.score(ITEM, "a")
    judge.score(ITEM, "b")
    assert judge.stats.judgements == 2
    assert judge.stats.input_tokens > 0 and judge.stats.output_tokens == 4


def test_rubric_kind_must_match():
    with pytest.raises(ValueError, match="a pairwise judge needs a pairwise rubric"):
        LLMPairwiseJudge(FakeLLM(), rubric="pointwise-helpfulness")


def test_registered_with_a_provider_by_name():
    judge = get_judge("llm-pairwise", provider="fake")
    assert isinstance(judge, LLMPairwiseJudge)
    assert judge.name == "fake:default (pairwise-helpfulness)"
