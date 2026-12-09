# Lesson 9: Measuring a detector (precision, recall, F1, AUROC)

## The setup

Every test example has a true **label**: hallucinated (positive) or supported
(negative). The detector gives a score; a threshold turns it into a prediction.
Four things can happen:

| | Detector says "hallucinated" | Detector says "supported" |
|---|---|---|
| **Really hallucinated** | True positive (TP): caught | False negative (FN): missed |
| **Really supported** | False positive (FP): false alarm | True negative (TN): correct pass |

## The metrics

- **Precision = TP / (TP + FP).** Of the answers we flagged, how many were
  really hallucinated? Low precision = many false alarms.
- **Recall = TP / (TP + FN).** Of the real hallucinations, how many did we
  catch? Low recall = many slip through.
- **F1 = 2 * P * R / (P + R).** One number that is only high when both are high.

Worked example: 20 hallucinated and 20 supported answers. The detector flags 18:
15 are real hallucinations, 3 are false alarms.

- Precision = 15 / 18 = 0.83
- Recall = 15 / 20 = 0.75
- F1 = 2 * 0.83 * 0.75 / (0.83 + 0.75) = 0.79

## Why not accuracy?

If 90% of answers are fine, a detector that always says "supported" is 90%
accurate and completely useless. Precision and recall look only at the class we
care about.

## The trade-off and AUROC

Lower the threshold and you catch more (recall up) but raise more false alarms
(precision down). So precision, recall and F1 all depend on the threshold.

**AUROC** removes that dependence. It answers: "if I pick one hallucinated and
one supported answer at random, how often does the detector give the
hallucinated one the higher score?"

- 1.0 = always (perfect ranking)
- 0.5 = coin flip (useless)

The ROC curve plots "hallucinations caught" against "false alarm rate" for every
possible threshold; AUROC is the area under it.

## Other things we report

- **Time per answer:** a detector that needs a minute is hard to use live.
- **95% confidence interval (bootstrap):** our test sets are small, so each
  number is uncertain. We resample the test set 1,000 times and report the range
  the number falls in. A wide range means "do not over-read this".
- **Per-dataset AUROC:** a detector can be good on one kind of data and poor on
  another.

## The test sets

| Set | What it is | Labels come from |
|---|---|---|
| RAGTruth (QA, test split) | Real answers from 6 LLMs | Human annotators |
| HotpotQA | Multi-step questions, answered by our Llama | Match with the gold answer |
| TruthfulQA | A true and a popular false answer per question | The dataset |
| Own set | 28 questions on our sample handbook, 10 unanswerable | Match with expected values |

Honest limits: the laptop run uses small samples; HotpotQA and own-set labels
come from text matching, not human reading; TruthfulQA here is an easy set.

## Where it is in the code

`eval/build_sets.py` (test sets), `eval/run_detectors.py` (raw scores),
`eval/report.py` (metrics, tuning, charts), `eval/results/REPORT.md` (output).

## Why one number is not enough (our own results)

Our test half has only 64 answers. Repeating the split 61 times, the F1 of the
proposal formula moved between 0.74 and 0.88. So report a range, say which data
the score comes from, and compare with a no-skill baseline: flagging every
answer already gives F1 0.65. Use the **Error analysis** tab to see why it failed.

## Viva questions

**Q: Which matters more here, precision or recall?**
Recall: a missed hallucination can mislead the user, a false alarm only costs a
retry or a warning. But very low precision makes users ignore the warnings.

**Q: What does an AUROC of 0.8 mean?**
In 80% of random (hallucinated, supported) pairs, the detector scores the
hallucinated answer higher.

**Q: Why is your F1 reported on a different half than the one used for tuning?**
To avoid overfitting: thresholds and weights are chosen on validation and
measured on test data they never saw.
