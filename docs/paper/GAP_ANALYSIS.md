# Gap analysis for paper version 2 (11 December 2026)

Inputs: the 30 journal papers supplied by the team (checked against Crossref, abstracts read; see
citation_check_*.md) and the first version of our paper (Study 1, RAGTruth QA).

## What the literature does
- Surveys and systematic reviews (Huang [2], Rahman [1], Abdullahi [3], Naser [4], Woesle [5],
  Lu [24], Wang [19], Ni [11]) map causes, taxonomies, detectors and metrics. They list datasets and
  metrics but report no controlled comparison of cheap detectors on human labels.
- Woesle [5]: 87.5% of systems use reactive/proactive (post-hoc) validation; asks for modular,
  ablation-friendly evaluation.
- Malin [8]: LLM-as-evaluator is usually the faithfulness metric that best matches humans
  (evidence mostly from large judges).
- Khan [30]: hallucination is not one thing (two-axis taxonomy); detectors evaluated with large
  commercial LLMs on HalluMix; near-ceiling F1 on synthetic data; the gain from taxonomy prompts over
  a strong plain prompt is not significant.
- New detectors (HaluCheck [13], HaluGNN [14], DCHD [28], SKGELM [26], SIC-AE [9]) and mitigation
  systems (Aftina [6], FactualRAG [22], RE-IAG [21], MKG [27], Faith-Rank [10], Dynamic RAG [18],
  KG-RAG for medicine [17], TrumorGPT [20]) mostly need large LLMs, several generations, graphs or
  training, and are evaluated with their own metrics.
- Small models: Pai [7] fine-tunes 1.5-4B models as RAG generators and judges them with automatic
  faithfulness metrics; cost is reported per GPU hour.
- Retrieval side: Faith-Rank [10] (relevance is not utility), Peng [23] (distorted corpus text),
  Ge [25] (a severity count is a weak proxy for impact), Kim [16] (testing RAG by chunk coverage).

## Gaps that our study can fill (and how)
G1. No study checks whether cheap detectors beat a trivial length baseline. Several reviews ([1],
    [8]) say metrics are limited but do not test against trivial baselines.
    -> Study 1 found NLI ~ word count on QA. Study 2 tests this on Summary and Data2txt (H1), and
       Part B3 controls for length (terciles, logistic regression).
G2. Taxonomies ([2], [30]) are not used to evaluate which kinds of hallucination cheap detectors
    miss. -> Part B1: AUROC and recall per RAGTruth type (evident/subtle x conflict/baseless).
G3. Detector results are usually reported on one task or on synthetic/balanced data ([30] synthetic
    F1 ~0.97). -> Study 2 (two more tasks, natural rates); Table of easy vs natural sets (Study 1).
G4. Generator dependence is not reported: a detector may only track which model wrote the answer
    (models differ in length and error rate). -> Part B2 per generator.
G5. Calibration of detector scores is rarely measured (reviews discuss reliability, not
    probabilities). -> Part B4: ECE and Brier, raw and Platt-scaled.
G6. Cost under a CPU budget: methods in [9], [21], [27], [28] need many LLM calls or GPUs; [7]
    reports GPU-hour cost for generators, not detectors. -> Part B5 and Study 1 timings.
G7. Small judges: [8] favours LLM judges from large-model evidence. -> Study 1: a 3B judge reached
    AUROC 0.565 (contradicts the generalisation to small judges).
G8. Claim decomposition for list answers (Study 1): not addressed by the supplied papers; kept from
    version 1 with its negative primary result.

## What is NOT filled (stated as limitations)
- Human re-labelling or a second annotator; languages other than English; detectors that need GPUs
  or large LLMs; domain transfer of LettuceDetect outside RAGTruth (all three tasks are still
  RAGTruth, and LettuceDetect was trained on its train split).
