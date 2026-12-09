# Experiment protocol (written 1 December 2026, before any result was seen)

## Questions
- **RQ1.** How good are CPU-only detectors on RAGTruth QA at its natural rate of hallucination?
- **RQ2.** Does cutting list answers into self-contained claims improve NLI checking compared with
  punctuation-only sentence splitting? Is the gain in list answers, as expected?
- **RQ3.** Does combining methods beat the best single method, and do results from small, easy test
  sets transfer to RAGTruth?

## Data
- Dev: 300 random RAGTruth QA answers of the train split (seed 42). Used for all choices.
- Test: all good-quality RAGTruth QA answers of the test split (875). Used only for reporting.
- Label 1 = at least one human-marked hallucinated span.
- Known contact with test data: 40 test answers were in our first evaluation, and the list problem
  was noticed by printing 4 test answers. We repeat the main result without those 40 answers.

## Primary analysis
- AUROC of NLI (max over claims), "short" against "naive", on all test answers.
- 95% interval and two-sided p value by paired bootstrap over questions (2,000 draws), because
  several answers share one question.

## Secondary analyses
- The same for list answers (2 or more items) and other answers.
- The ways "lines" and "always"; aggregation max, mean, blend. All are reported.
- F1 with thresholds chosen by 5-fold cross-fitting over questions (threshold from four folds,
  measured on the fifth), the same for every method.
- Baselines: flag everything; number of words; number of claims. Long answers have more chances to
  be flagged, so a detector should beat length.
- LettuceDetect was trained on the RAGTruth train split, so its result is a same-dataset result.
- Llama 3.2 3B judge on the first 200 answers of the random order; other methods are also reported
  on the same 200.
- Self-consistency is not used here: the answers come from other models, so samples from our Llama
  would measure agreement between models.

## Rules
- Nothing is changed after the test results are seen. Failed rows are tried again once and counted.
- A null or negative result is reported like a positive one.
