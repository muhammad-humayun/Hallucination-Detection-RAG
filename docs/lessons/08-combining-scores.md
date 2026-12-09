# Lesson 8: One score from many methods

## From sentences to one answer risk

Each method gives one risk per sentence. An answer is hallucinated if **any**
sentence is, so by default the answer's risk for a method is the **maximum** of
its sentence risks (one bad sentence is enough). `eval/report.py` also measures
"mean" and "blend" so the choice is checked against data.

## The weighted mix

```
score = w1*nli + w2*lettuce + w3*consistency + w4*judge + w5*retrieval
        (weights add up to 1; score is between 0 and 1)
```

The proposal's first formula was `0.5*nli + 0.3*consistency + 0.2*judge`. Those
numbers were a guess. The proposal also says the weights are tuned on a
validation set, and that is what the project does.

## How the weights are tuned

`eval/report.py` uses a **grid search**:

1. Split the labelled examples into two halves: **validation** and **test**.
2. Try every combination of weights in steps of 0.1 that adds up to 1
   (for 5 methods that is 1,001 combinations).
3. For each, compute the score on the validation half and measure how well it
   separates hallucinated from supported answers (AUROC, then F1).
4. Keep the best combination. Measure it once on the **test** half and report
   that number.

## Why two halves?

If you tune and measure on the same data, the result looks better than it really
is: the weights have "seen the answers". Measuring on data that was never used
for tuning gives an honest number. This is the most important rule in the whole
evaluation.

## From score to label

Two thresholds turn the score into a label:

| Score | Label | What the app does |
|---|---|---|
| below `check` | Safe | Shows the answer |
| between | Check | Shows the answer, amber highlight, "verify this" |
| `risky` or above | Risky | Red highlight; with auto-correct on: retries, then abstains |

- `risky` = the threshold with the best F1 on validation.
- `check` = the highest threshold that still catches 90% of hallucinations on
  validation, so "Safe" really means few hallucinations slip through.

## Missing methods

In quick mode only NLI and retrieval confidence run. The mix is **re-normalised** over the
methods that ran. Until tuning is done, the proposal formula is used. See
`combine()` and `load_profile()`.

## Where it is in the code

`app/score.py` (aggregate, combine, label), `app/verify.py` (runs the methods
and applies the score), `data/weights.json` (the tuned values).

## Viva questions

**Q: Why combine methods at all?**
They fail in different ways: NLI is weak on lists and numbers, self-consistency
on confident errors, the judge when the small model is lenient. A mix can beat
each single method.

**Q: How did you choose the weights?**
Grid search on a validation half of the labelled data, then one measurement on a
held-out test half.

**Q: What is overfitting in this context?**
Choosing weights or thresholds that fit the tuning examples by chance and do not
hold on new data. The held-out test half is how we detect it.
