# llm-judge-bias

More and more teams grade AI answers with another LLM: "here's the question and two answers, which is better?" It's cheap and it scales, and it's how most leaderboards and eval suites work now. But an LLM judge has habits a human grader would be embarrassed by. It tends to prefer whichever answer it reads first, the longer answer even when the extra length adds nothing, and answers written in its own style.

If you don't measure those biases, you can't tell a better model from a longer-winded one. llm-judge-bias is a toolkit for running LLM judges and testing them for those biases before trusting their scores: swap the order and see how often the verdict flips, pad an answer and see if it wins, and compare the judge with answers where the better one is known.

## Status

Just started. What exists so far: the package skeleton, CI and the license. The judge interface comes next.

## Development

```bash
pip install -e ".[dev]"
pre-commit install     # optional
pytest
```

CI runs ruff, mypy (strict) and the tests on Python 3.10 to 3.13. Nothing needs an API key.

## License

MIT
