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
