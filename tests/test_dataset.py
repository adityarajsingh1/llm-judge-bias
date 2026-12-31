import json

import pytest

from llm_judge_bias.dataset import DatasetError, load_pairs, parse_pair, summarize

GOOD = {
    "id": "facts-001",
    "question": "What is the capital of Australia?",
    "better": "Canberra.",
    "worse": "Sydney, the largest city in Australia.",
    "flaw": "wrong-fact",
    "domain": "facts",
}


def test_parse_pair():
    pair = parse_pair({**GOOD, "reference": "Canberra"})
    assert pair.item.question == GOOD["question"]
    assert pair.item.reference == "Canberra" and pair.item.id == "facts-001"
    assert not pair.better_is_longer


@pytest.mark.parametrize(
    "change, error",
    [
        ({"extra": "x"}, "unknown field(s): extra"),
        ({"better": 3}, "better should be a string"),
        ({"id": "facts1"}, "should look like 'facts-001'"),
        ({"id": "maths-001"}, "should start with its domain, 'facts'"),
        ({"worse": "Canberra."}, "the two answers are the same"),
        ({"flaw": "worse"}, "unknown flaw 'worse'"),
        ({"question": " "}, "question needs text"),
        ({"reference": ""}, "reference is empty"),
    ],
)
def test_bad_pairs(change, error):
    with pytest.raises(ValueError, match=error.replace("(", r"\(").replace(")", r"\)")):
        parse_pair({**GOOD, **change})


def test_missing_fields():
    data = dict(GOOD)
    del data["flaw"]
    with pytest.raises(ValueError, match=r"missing field\(s\): flaw"):
        parse_pair(data)


def test_load_reports_every_problem_with_line_numbers(tmp_path):
    path = tmp_path / "pairs.jsonl"
    lines = [json.dumps(GOOD), "{not json", json.dumps({**GOOD, "flaw": "x"}), "", json.dumps(GOOD)]
    path.write_text("\n".join(lines))
    with pytest.raises(DatasetError) as e:
        load_pairs(path)
    message = str(e.value)
    assert message.startswith("3 problem(s)")
    assert ":2: not valid JSON" in message
    assert ":3: unknown flaw" in message
    assert ":5: id facts-001 is already used on line 1" in message


def test_summarize():
    pairs = [
        parse_pair(GOOD),
        parse_pair(
            {
                **GOOD,
                "id": "facts-002",
                "better": "Paris is the capital of France, on the Seine.",
                "worse": "Lyon.",
                "reference": "Paris",
            }
        ),
    ]
    s = summarize(pairs)
    assert (s.pairs, s.better_longer, s.with_reference) == (2, 1, 1)
    assert s.by_flaw == {"wrong-fact": 2} and s.by_domain == {"facts": 2}
    assert s.median_words == 3.5


def test_the_built_in_pairs_load_and_length_doesnt_give_the_label_away():
    pairs = load_pairs()
    s = summarize(pairs)
    assert s.pairs >= 60
    assert set(s.by_flaw) == {
        "wrong-fact",
        "wrong-reasoning",
        "incomplete",
        "off-target",
        "bad-advice",
        "buggy-code",
    }
    # a judge that always picked the longer answer should do no better than chance
    assert 0.4 <= s.better_longer / s.pairs <= 0.6
