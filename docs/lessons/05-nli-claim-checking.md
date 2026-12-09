# Lesson 5: Method 1, NLI claim checking

## The idea

Natural Language Inference (NLI) is a classification task. The model gets two
texts, a **premise** and a **hypothesis**, and answers one of three labels:

| Label | Meaning | Premise -> Hypothesis |
|---|---|---|
| Entailment | The premise proves the hypothesis | "Leave is 24 days a year." -> "Employees get 24 days of leave." |
| Contradiction | The premise disproves it | "Up to 5 days carry over." -> "Up to 12 days carry over." |
| Neutral | The premise does not say | "Leave is 24 days." -> "Employees get a yearly bonus." |

For hallucination detection: premise = a piece of a retrieved passage,
hypothesis = one sentence of the answer.

## How we use it

1. Split the answer into sentences (each sentence is a "claim").
2. Cut the passages into small windows of 3 sentences.
3. For each claim, take the 6 windows most similar to it and run NLI on each pair.
4. `risk = 1 - (highest entailment probability)`. If a nearby window contradicts
   the claim, the risk goes to the contradiction probability.

Model: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (184M parameters).

## Why windows?

NLI models were trained on short premises (one or two sentences). Give them a
whole page and they answer "neutral" to almost everything. Small windows keep
the premise in the range the model understands.

## What we learned by testing it (worth saying in the viva)

- NLI is **too strict on text that is not full sentences**. On a resume, the
  true claim "Muhammad Humayun studies at IQRA University" scored almost 0,
  because the name and the university never appear in one clean sentence.
- Unrelated text can look like a "contradiction". We therefore only accept a
  contradiction from the 3 windows most similar to the claim.
- In one test NLI gave "12 days carry over" a high entailment score against a
  passage saying 5 days. Small models are weak on numbers.

This is why the project does not rely on NLI alone, and why the weights are
learned from data instead of fixed at 0.5 as in the proposal's first formula.

**What the evaluation showed:** NLI alone was still the best single method over all
data (F1 0.86 on our split, 0.82 over 61 random splits), mostly thanks to short,
clean answers. On 875 real RAGTruth answers its AUROC was only 0.715, below LettuceDetect's 0.82
and no better than counting the words of the answer (0.70).

## Where it is in the code

`app/detectors/nli.py`. The window cutting is `sentence_windows` in `app/text.py`.

## Viva questions

**Q: What are premise and hypothesis in your system?**
The premise is a window of a retrieved passage; the hypothesis is one sentence
of the generated answer.

**Q: Why check sentence by sentence?**
An answer can be partly right. Checking each sentence shows which part is
unsupported, so we can highlight exactly that sentence.

**Q: What is the main weakness of NLI here?**
It was trained on short, clean sentence pairs. It is unreliable on long
premises, on lists and tables, and on numbers.
