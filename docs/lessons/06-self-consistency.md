# Lesson 6: Method 2, self-consistency (SelfCheckGPT style)

## The idea

Ask a student the same question three times. If they know the answer, you get
the same answer three times. If they are guessing, you get three different
answers.

An LLM behaves the same way. When the passages clearly contain the answer, the
model says the same thing every time. When it is inventing, the invented detail
changes from run to run. SelfCheckGPT (Manakul et al., 2023) turns this into a
detector, and it needs no labelled data and no access to the model's internals.

## How we use it

1. Keep the original answer (generated at temperature 0).
2. Ask Llama the same question 3 more times at **temperature 1.0**, so each run
   is free to differ.
3. For each sentence of the original answer, ask the NLI model how much each
   extra answer **agrees with** (entailment) or **contradicts** it.
4. Risk against one extra answer = `P(contradiction) / (P(contradiction) + P(entailment))`.
   The sentence's risk is the average over the extra answers. An extra answer
   that says "I don't know" counts as full risk.

### A mistake we made first, and the fix

Our first version used `risk = 1 - P(entailment)`: "the extra answer does not
prove the sentence". That flagged correct answers. The original answer was
"Northwind Robotics was founded in 2014 in Lahore by Sara Qureshi and Bilal
Ahmed"; one extra answer was just "Northwind Robotics was founded in 2014."
The short answer does not *prove* the long one (it never mentions Lahore), so
the correct sentence got a high risk.

A shorter answer is not a disagreement. The published SelfCheckGPT-NLI formula
ignores the "neutral" class for exactly this reason and compares only
contradiction against entailment. After the change, correct answers scored
0.13-0.28 and false ones 0.99-1.0 on our test cases.

Example, question "What is the yearly bonus?" on a document with no bonus:

| | Answer |
|---|---|
| Original | "Employees get a bonus of two months' salary." |
| Sample 1 | "I don't know." |
| Sample 2 | "The bonus is 10% of salary." |
| Sample 3 | "I don't know." |

Two samples abstain (risk 1.0 each) and one contradicts the amount, so the
sentence's risk is close to 1.0.

## Strengths and limits

- **Strength:** works even when the passages are hard for NLI to read, because
  it compares answers with answers (clean prose with clean prose).
- **Limit:** a model can be **consistently wrong**. If it makes the same mistake
  every time, self-consistency sees agreement and reports low risk.
- **Cost:** 3 extra generations per answer. On a CPU that is the slowest method,
  so it can be switched off with the "Full check" toggle.

## Where it is in the code

`app/detectors/consistency.py`: `sample_answers` and `run`. Settings:
`consistency_samples` and `consistency_temperature` in `app/config.py`.

## Viva questions

**Q: Why does disagreement between samples indicate hallucination?**
Facts the model reads from the passages are stable across runs. Invented details
come from random sampling, so they change.

**Q: Why temperature 1.0 for the samples?**
At temperature 0 every run gives the same text, so there would be nothing to
compare. Randomness is needed to reveal uncertainty.

**Q: When does self-consistency fail?**
When the model is confidently and repeatedly wrong, for example a popular
misconception it learned in training.
