from llm_judge_bias.cli import main


def test_dataset(capsys):
    assert main(["dataset"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("62 pairs, 27 with a reference answer\n")
    assert "| wrong-fact | 33 |" in out
    assert "| facts | 13 |" in out


def test_dataset_errors(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n")
    assert main(["dataset", "--pairs", str(bad)]) == 1
    assert "not valid JSON" in capsys.readouterr().err
    assert main(["dataset", "--pairs", str(tmp_path / "missing.jsonl")]) == 1


def test_rubrics(capsys):
    assert main(["rubrics"]) == 0
    assert "pairwise-helpfulness     Say which of two answers" in capsys.readouterr().out
    assert main(["rubrics", "--show", "pointwise-correctness"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# pointwise-correctness (pointwise)\n\n## system\n")
    assert "{reference}" in out
    assert main(["rubrics", "--show", "nope"]) == 1


def test_position_with_a_simulated_judge(capsys):
    assert main(["position", "--position-bias", "0.3"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("judge: simulated (position +0.3, verbosity +0, noise 0)\n62 pairs")
    assert "flip rate: 62/62 (100%)" in out
    assert out.rstrip().endswith("(a simulated judge with planted biases, not a real model)")


def test_position_with_an_llm_judge_on_the_fake_provider(capsys):
    assert main(["position", "--judge", "llm-pairwise", "--provider", "fake"]) == 0
    out = capsys.readouterr().out
    # the fake LLM's empty replies can't be read, so every pair is left out
    assert "0 pairs, each judged in both orders (62 left out" in out
    assert "simulated judge" not in out


def test_position_needs_a_pairwise_judge(capsys):
    assert main(["position", "--judge", "nope"]) == 1
    assert "no judge called 'nope'" in capsys.readouterr().err
