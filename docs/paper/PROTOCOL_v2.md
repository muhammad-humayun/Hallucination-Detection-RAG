# Protocol for Study 2 and the extra analyses (written 11 December 2026, before any Study 2 score was seen)

Study 1 (PROTOCOL.md) tested NLI claim checking on 875 RAGTruth QA test answers. Its main
findings were that zero-shot NLI did not beat answer length and that LettuceDetect was best. The
literature review for the second version of the paper showed gaps that this protocol addresses.
Study 2 is new data. Part B reuses Study 1 scores in ways that were not planned in Study 1, so it is
labelled exploratory in the paper.

## Part A: Study 2, other RAGTruth tasks (confirmatory, new data)

Data: good-quality answers of the RAGTruth TEST split for Summary (news) and Data2txt (structured
business data with reviews), in a random order fixed with seed 42. The number per task, N, is fixed
from a timing run of 6 answers per task (whose scores are not looked at) so that each task fits in
about 3 hours: N is written below before the runs start. The first N answers of the order are used.
Contexts are cut to 1,500 words, as in Study 1. Data2txt context is the structured data as text.

Methods (unchanged from the application and Study 1): NLI with "short" claims, max over claims;
LettuceDetect base, max over claims; baselines: number of words, number of claims, flag everything.

Hypotheses:
- H1 (length baseline). On each task, the AUROC of NLI minus the AUROC of word count is reported
  with a 95% paired bootstrap interval over source documents (2,000 draws). Study 1 predicts that
  the interval includes 0.
- H2 (trained detector). LettuceDetect has a higher AUROC than NLI on each task.
- H3 (task dependence). NLI on Data2txt (structured input, not sentences) is lower than on Summary.

F1 with thresholds from 5-fold cross-fitting over source documents, as in Study 1.

## Part B: extra analyses of the Study 1 QA scores (exploratory, already-seen data)

B1. Hallucination type. RAGTruth labels each span as Evident/Subtle and Conflict/Baseless Info. For
    each type: AUROC of answers having that type against all non-hallucinated answers, and the
    share of them flagged at the cross-fitted threshold.
B2. Generator model. AUROC per generating model (six models), and the length of their answers.
B3. Length control. (a) AUROC within word-count terciles; (b) cross-fitted logistic regression with
    log(words) only vs log(words) + detector score, and the AUROC gain with a bootstrap interval.
B4. Calibration. Expected calibration error (10 equal-width bins) and Brier score, raw and after
    cross-fitted Platt scaling.
B5. Cost. AUROC against median seconds per answer on our CPU.

These analyses are also run on the Study 2 data where the labels allow it (B1 to B4).

## Rules
- Nothing in Part A is changed after its scores are seen. Failed rows are tried once more and counted.
- Null and negative results are reported like positive ones. No correction for multiple tests is
  applied; intervals are reported and Part B is called exploratory.

## Sample size (filled in after the timing run, before scoring)
Timing run (6 answers per task; only seconds, words and claims were printed, no scores): median
10.3 s per answer for Summary and 32.4 s for Data2txt on our CPU. With about 3 hours per task:
- Summary: N = 900, i.e. all good-quality test answers.
- Data2txt: N = 330, the first 330 of the seeded order.
The timing rows are deleted and scored again in the main run.
