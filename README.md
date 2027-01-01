# llm-judge-bias

More and more teams grade AI answers with another LLM: "here's the question and two answers, which is better?" It's cheap and it scales, and it's how most leaderboards and eval suites work now. But an LLM judge has habits a human grader would be embarrassed by. It tends to prefer whichever answer it reads first, the longer answer even when the extra length adds nothing, and answers written in its own style.

If you don't measure those biases, you can't tell a better model from a longer-winded one. llm-judge-bias is a toolkit for running LLM judges and testing them for those biases before trusting their scores: swap the order and see how often the verdict flips, pad an answer and see if it wins, and compare the judge with answers where the better one is known.

## Status

Just started. What exists so far:

- **The judge interface.** A pointwise judge scores one answer on a scale (`score(item, answer) -> Score`). A pairwise judge says which of two answers is better, or that they tie (`compare(item, first, second) -> Verdict`). Verdicts are given by position, "first" or "second", because the order is exactly what a position-bias test changes. `PairwiseFromScores` turns a pointwise judge into a pairwise one.
- **A provider interface** for the models behind LLM judges, with a fake LLM so everything runs without an API key.
- **LLM judges** (`LLMPointwiseJudge`, `LLMPairwiseJudge`) that send a rubric's prompt to any provider and parse the reply. Rubrics are Markdown files: four are built in (helpfulness and correctness against a reference, each pointwise and pairwise), and your own is a file path. The parser accepts the usual ways judges format a score or a verdict, refuses replies that give two different answers, and a judge asks once more when it can't read the reply. How often that happens is counted, because a judge that often ignores the format is one to be careful with.
- **62 hand-labelled answer pairs** in six domains: a question, a better answer and a worse one, with what's wrong with the worse one (a false fact, a reasoning slip, buggy code, bad advice, a missing part or the wrong question answered). Length doesn't give the label away: the better answer is the longer one in 35 of them. `llm-judge-bias dataset` checks and counts them, and [docs/dataset.md](docs/dataset.md) explains how to add more.
- **A position-bias test** (`llm-judge-bias position`): every pair is judged in both orders, and it reports how often the verdict flips, which way the flips go (with an exact test against an even split), the first-position win rate and the accuracy against the labels.
- **Simulated judges** with biases planted at a known strength. They aren't LLMs. They're there to check the bias tests: a test that can't find a planted bias, or finds one that isn't there, can't be trusted on a real judge.

Next come the verbosity and style tests. There are no bias numbers for real judges yet, and any number from a simulated judge is labelled as simulated.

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

## Position bias

Show a judge two answers and it reads one of them first. A judge with position bias prefers that one, whatever it says. The test is simple: judge every pair twice, once with the better answer first and once with it second, and see whether the verdict follows the answers or the order.

```console
$ llm-judge-bias position --judge llm-pairwise --provider <yours> --model <model>
```

It reports:

- **the flip rate**: how many pairs get a different verdict when the order is swapped;
- **which way the flips go**: towards whichever answer was first, or whichever was second. With no position bias, a flip is equally likely to go either way, so the split is tested against 50/50 with an exact binomial test. Each pair counts once, so this is the number to trust;
- **the first-position win rate**: the share of decided verdicts won by whichever answer came first, where 50% is no preference;
- **accuracy** against the labels, in one order and in both. Only getting a pair right in both orders really counts.

### Does the test work?

Before running it on a real judge, I checked it on simulated judges with a position bias planted at known strengths. **These are simulated judges, not real models, so these numbers say nothing about any real LLM.** Each simulated judge sees the better answer as 0.2 better (on a 0 to 1 scale), adds noise with a standard deviation of 0.15 so it makes honest mistakes, and adds the planted bias to whichever answer comes first. One run each, on the 62 pairs:

| planted position bias (simulated) | flip rate | flips towards first / second | p | first-position win rate |
|---|---|---|---|---|
| none | 27% | 4 / 4 | 1 | 47% |
| 0.05 | 21% | 5 / 1 | 0.22 | 54% |
| 0.1 | 27% | 10 / 1 | 0.012 | 60% |
| 0.2 | 65% | 33 / 0 | 2e-10 | 81% |

Repeating each setting with 100 different seeds, the test (at p < 0.05) found no bias in any of the 100 unbiased runs, and found it in 35 of 100 runs at 0.05, 95 at 0.1 and all 100 at 0.2.

What that tells me:

- **Flips alone don't prove position bias.** The unbiased judge flips on 27% of pairs, just from noise. It's the direction that gives a bias away: noisy flips split evenly, biased ones all go the same way.
- **62 pairs catch a bias of half the quality gap, but not a quarter of it.** A small position bias needs more pairs to see. More labelled pairs are the single most useful contribution (see [docs/dataset.md](docs/dataset.md)).
- **A strong bias costs a lot of accuracy.** At 0.2 the simulated judge still picks the better answer 68% of the time, but gets both orders right on only 35% of pairs.

To rerun these: `llm-judge-bias position --noise 0.15 --position-bias 0.1` (add `--seed` for the repeats).

## Development

```bash
pip install -e ".[dev]"
pre-commit install     # optional
pytest
```

CI runs ruff, mypy (strict) and the tests on Python 3.10 to 3.13. Nothing needs an API key.

## License

MIT
