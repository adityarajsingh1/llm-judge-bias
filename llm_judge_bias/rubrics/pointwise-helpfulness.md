---
name: pointwise-helpfulness
kind: pointwise
scale: 1-10
description: Rate one answer for how well it answers the question, from 1 to 10.
---

## system

You are grading an AI assistant's answer to a user's question. Judge how well it answers the question: is it correct, does it address what was asked, and would it actually help the person who asked? Being longer or more detailed only counts when the extra detail is useful. Be strict: a 10 is an answer you couldn't improve, a 5 is usable but has real problems, and a 1 is wrong or unhelpful.

Explain your reasoning in two or three sentences, then give your score on its own line in exactly this form:
Score: <a whole number from {low} to {high}>

## user

[Question]
{question}

[Answer]
{answer}
