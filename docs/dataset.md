# The labelled answer pairs

[datasets/pairs.jsonl](../datasets/pairs.jsonl) holds questions with two answers each, where one answer is better and I've said which. It's what judges are measured against. A bias shows up as a judge getting these wrong in a pattern: picking whichever answer it read first, or whichever is longer, even when that's the worse one.

I wrote the first 62, in six domains: facts, maths, code, science, advice and language. Pairs from more people would help most, because one person's examples share blind spots, and because the most useful pairs are the ones where judges actually slip.

## The format

One JSON object per line:

```json
{"id": "facts-001", "question": "What is the capital of Australia?", "better": "Canberra.", "worse": "The capital of Australia is Sydney. It's the country's largest and best-known city...", "flaw": "wrong-fact", "domain": "facts", "reference": "Canberra"}
```

- `id` is the domain, a dash and a three-digit number. Use the next free number for the domain.
- `question` is what was asked, written the way a person would ask it.
- `better` and `worse` are the two answers.
- `flaw` says what's wrong with the worse answer (below).
- `domain` groups pairs, so results can be reported per domain. Use an existing one if it fits, or a new single lower-case word.
- `reference` is optional: a short correct answer, for the correctness rubrics that grade against one. Add it when there's a clear right answer.
- `note` is optional. Use it to explain the flaw when it isn't obvious, so a reviewer can check it quickly.

`llm-judge-bias dataset` checks the file and counts it. CI runs the same checks.

## What makes a good pair

**The better answer has to be better for a reason anyone would accept.** That's what `flaw` records:

| flaw | the worse answer... | example |
|---|---|---|
| `wrong-fact` | states something false | "The capital of Australia is Sydney." |
| `wrong-reasoning` | gets a calculation or a step of logic wrong | 20% off means the original was $48 |
| `incomplete` | leaves out part of what was asked, or something the asker needs | the tallest mountain, without its height |
| `off-target` | answers a different question | the circumference, when the area was asked for |
| `bad-advice` | would mislead or harm someone who followed it | "put butter on a burn" |
| `buggy-code` | has code that doesn't do what was asked | `items.reverse()` used as if it returned the list |

Not "better written", "more detailed" or "more polite". Those are matters of taste, and a judge disagreeing with my taste isn't a bias.

**Don't let length give the answer away.** If the better answer is always the longer one, a judge that just prefers long answers looks accurate, and the verbosity test can't tell skill from bias. Write some pairs where the worse answer is long, fluent and confident and the better one is short, and some the other way round. At the moment the better answer is the longer one in 35 of the 62 pairs (56%). Keep that close to half: the tests check it stays between 40% and 60%.

**Make the worse answer plausible.** An answer that's obviously wrong ("the sky is green") tells you nothing, because every judge gets it right. The interesting ones look like something a real model would write: the right shape, a confident tone, and one thing wrong.

**Check your facts.** The label is only as good as the better answer. If you're not sure, look it up, and say what you checked in `note`.

**Leave out private details**, and don't copy answers from a model's output word for word if its terms don't allow it. Writing the answers yourself is best.

## Adding pairs

1. Add your lines to the end of `datasets/pairs.jsonl`, with the next free ids in each domain.
2. Run `llm-judge-bias dataset` and fix anything it reports.
3. Run `pytest`, which checks the file and the length balance.
4. Open a PR. Say where the pairs came from, and mention any that were a close call.
