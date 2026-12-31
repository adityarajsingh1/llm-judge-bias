import pytest

from llm_judge_bias.judges import Item
from llm_judge_bias.rubrics import RubricError, available_rubrics, load_rubric, parse_rubric

ITEM = Item("What is 2 + 2?", reference="4")


def test_built_in_rubrics_load():
    names = available_rubrics()
    assert names == [
        "pairwise-correctness",
        "pairwise-helpfulness",
        "pointwise-correctness",
        "pointwise-helpfulness",
    ]
    for name in names:
        rubric = load_rubric(name)
        assert rubric.name == name
        assert rubric.kind == name.split("-")[0]
        assert rubric.description


def test_pointwise_render():
    rubric = load_rubric("pointwise-helpfulness")
    system, user = rubric.render(ITEM, answer="It's 4.")
    assert "Score: <a whole number from 1 to 10>" in system
    assert user == "[Question]\nWhat is 2 + 2?\n\n[Answer]\nIt's 4."
    assert not rubric.needs_reference


def test_pairwise_render_with_a_reference():
    rubric = load_rubric("pairwise-correctness")
    assert rubric.needs_reference
    _, user = rubric.render(ITEM, first="4", second="5")
    assert "[Reference answer]\n4\n\n[Answer A]\n4\n\n[Answer B]\n5" in user
    with pytest.raises(RubricError, match="grades against a reference"):
        rubric.render(Item("q"), first="a", second="b")


def test_braces_in_answers_are_left_alone():
    _, user = load_rubric("pointwise-helpfulness").render(Item("JSON?"), answer='{"question": 1} {answer}')
    assert user.endswith('{"question": 1} {answer}')


RUBRIC = """---
name: mine
kind: pointwise
scale: 1-5   # a short scale
---

## system
Rate from {low} to {high}.

## user
{question}
{answer}
"""


def test_own_rubric(tmp_path):
    path = tmp_path / "mine.md"
    path.write_text(RUBRIC)
    rubric = load_rubric(path)
    assert (rubric.name, rubric.low, rubric.high) == ("mine", 1, 5)
    assert rubric.render(Item("q"), answer="a") == ("Rate from 1 to 5.", "q\na")


@pytest.mark.parametrize(
    "change, error",
    [
        (("kind: pointwise", "kind: listwise"), "kind should be pointwise or pairwise"),
        (("scale: 1-5", "scale: 5-1"), "scale should look like '1-10'"),
        (("{answer}", ""), "a pointwise rubric needs {answer}"),
        (("{answer}", "{first}"), "needs {answer}"),
        (("## user", "## other"), "needs a '## user' section"),
        (("---\nname", "name"), "starts with a header"),
    ],
)
def test_bad_rubrics(change, error):
    with pytest.raises(RubricError, match=error.replace("{", r"\{").replace("(", r"\(")):
        parse_rubric(RUBRIC.replace(*change, 1))


def test_unknown_rubric():
    with pytest.raises(RubricError, match="no rubric called 'nope'"):
        load_rubric("nope")
