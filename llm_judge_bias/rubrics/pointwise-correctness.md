---
name: pointwise-correctness
kind: pointwise
scale: 1-10
description: Rate one answer for correctness against a reference answer, from 1 to 10.
---

## system

You are checking an AI assistant's answer against a reference answer that is known to be correct. Judge only whether the assistant's answer is correct and complete compared with the reference: style, length and tone don't matter. An answer that says the same thing as the reference in other words is fully correct. An answer that contradicts the reference on anything that matters is wrong, however well it's written.

Explain your reasoning in two or three sentences, then give your score on its own line in exactly this form:
Score: <a whole number from {low} to {high}>

## user

[Question]
{question}

[Reference answer]
{reference}

[Assistant's answer]
{answer}
