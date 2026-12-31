# llm-judge-bias

More and more teams grade AI answers with another LLM: "here's the question and two answers, which is better?" It's cheap and it scales, and it's how most leaderboards and eval suites work now. But an LLM judge has habits a human grader would be embarrassed by. It tends to prefer whichever answer it reads first, the longer answer even when the extra length adds nothing, and answers written in its own style.

If you don't measure those biases, you can't tell a better model from a longer-winded one. llm-judge-bias is a toolkit for running LLM judges and testing them for those biases before trusting their scores: swap the order and see how often the verdict flips, pad an answer and see if it wins, and compare the judge with answers where the better one is known.

## Status

Just started. What exists so far:

- **The judge interface.** A pointwise judge scores one answer on a scale (`score(item, answer) -> Score`). A pairwise judge says which of two answers is better, or that they tie (`compare(item, first, second) -> Verdict`). Verdicts are given by position, "first" or "second", because the order is exactly what a position-bias test changes. `PairwiseFromScores` turns a pointwise judge into a pairwise one.
- **A provider interface** for the models behind LLM judges, with a fake LLM so everything runs without an API key.
- **LLM judges** (`LLMPointwiseJudge`, `LLMPairwiseJudge`) that send a rubric's prompt to any provider and parse the reply. Rubrics are Markdown files: four are built in (helpfulness and correctness against a reference, each pointwise and pairwise), and your own is a file path. The parser accepts the usual ways judges format a score or a verdict, refuses replies that give two different answers, and a judge asks once more when it can't read the reply. How often that happens is counted, because a judge that often ignores the format is one to be careful with.
- **62 hand-labelled answer pairs** in six domains: a question, a better answer and a worse one, with what's wrong with the worse one (a false fact, a reasoning slip, buggy code, bad advice, a missing part or the wrong question answered). Length doesn't give the label away: the better answer is the longer one in 35 of them. `llm-judge-bias dataset` checks and counts them, and [docs/dataset.md](docs/dataset.md) explains how to add more.
- **Simulated judges** with biases planted at a known strength. They aren't LLMs. They're there to check the bias tests: a test that can't find a planted bias, or finds one that isn't there, can't be trusted on a real judge.

Next come the bias tests themselves, starting with position bias. There are no bias numbers for real judges yet, and any number from a simulated judge will always be labelled as simulated.

## Trying it

```bash
pip install -e ".[dev]"
```

```python
from llm_judge_bias import Item, SimulatedJudge

item = Item("Why is the sky blue?")
good = "Sunlight scatters off air molecules, and blue light scatters the most."
weak = "Because it reflects the ocean."
quality = {good: 0.8, weak: 0.3}  # true quality, 0 to 1

# a simulated judge that adds 0.6 to whichever answer it reads first
judge = SimulatedJudge(quality, position_bias=0.6)
judge.compare(item, good, weak).winner  # 'first': the better answer, shown first
judge.compare(item, weak, good).winner  # 'first' again: the order beat the quality
```

A judge whose verdict changes when you swap the answers is telling you about the order, not the answers. Measuring how often that happens, on real judges, is what this project is for.

## Development

```bash
pip install -e ".[dev]"
pre-commit install     # optional
pytest
```

CI runs ruff, mypy (strict) and the tests on Python 3.10 to 3.13. Nothing needs an API key.

## License

MIT
