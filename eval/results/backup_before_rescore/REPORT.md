# Evaluation results

138 answers scored (75 to tune, 63 to test). Abstentions ("I don't know") are left out because there is nothing to check.

## Detector quality on the test half

| Method | Precision | Recall | F1 | AUROC | Threshold |
|---|---|---|---|---|---|
| NLI claim check | 0.82 | 0.90 | 0.86 | 0.92 | 0.93 |
| LettuceDetect | 0.84 | 0.70 | 0.76 | 0.83 | 0.62 |
| Retrieval confidence | 0.48 | 1.00 | 0.65 | 0.49 | 0.00 |
| Self-consistency | 0.68 | 0.77 | 0.72 | 0.86 | 0.63 |
| LLM judge | 0.58 | 0.87 | 0.69 | 0.65 | 1.00 |
| Proposal formula (0.5/0.3/0.2) | 0.74 | 0.87 | 0.80 | 0.90 | 0.73 |
| Combined, all 5 (tuned) | 0.74 | 0.87 | 0.80 | 0.91 | 0.47 |
| Combined, proposal 4 (tuned) | 0.67 | 0.87 | 0.75 | 0.90 | 0.60 |
| Combined, quick 2 (tuned) | 0.81 | 0.83 | 0.82 | 0.91 | 0.75 |
| Combined, proposal 3 (tuned) | 0.67 | 0.87 | 0.75 | 0.90 | 0.60 |

Tuned weights:

- **Combined, all 5 (tuned):** nli 0.2, lettuce 0.3, retrieval 0.1, consistency 0.3, judge 0.1. 95% interval: F1 0.68-0.9, AUROC 0.83-0.97.
- **Combined, proposal 4 (tuned):** nli 0.6, retrieval 0.1, judge 0.3. 95% interval: F1 0.63-0.86, AUROC 0.81-0.97.
- **Combined, quick 2 (tuned):** nli 0.8, retrieval 0.2. 95% interval: F1 0.71-0.92, AUROC 0.83-0.97.
- **Combined, proposal 3 (tuned):** nli 0.6, judge 0.4. 95% interval: F1 0.63-0.86, AUROC 0.82-0.97.

## AUROC by dataset (all examples)

| Dataset | n | hallucinated | NLI claim check | LettuceDetect | Retrieval confidence | Self-consistency | LLM judge | Combined |
|---|---|---|---|---|---|---|---|---|
| hotpot | 23 | 5 | 0.48 | 0.47 | 0.43 | 0.35 | 0.46 | 0.44 |
| own | 46 | 28 | 0.99 | 0.88 | 0.65 | 1.0 | 0.97 | 1.0 |
| ragtruth | 39 | 19 | 0.8 | 0.92 | 0.57 | 0.5 | 0.49 | 0.9 |
| truthfulqa | 30 | 15 | 0.94 | 0.71 | 0.5 | 0.88 | 0.63 | 0.95 |

## Faithfulness (RAGAS definition, judged by Llama 3.2)

Share of an answer's sentences that the judge finds supported by the context. Computed with our own judge prompt, not with the `ragas` library.

| Dataset | Supported answers | Hallucinated answers |
|---|---|---|
| hotpot | 0.84 | 0.8 |
| own | 0.94 | 0.0 |
| ragtruth | 0.73 | 0.8 |
| truthfulqa | 0.27 | 0.0 |

## Seconds per answer (CPU)

| Method | Seconds |
|---|---|
| NLI claim check | 2.9 |
| LettuceDetect | 0.7 |
| Retrieval confidence | 0.1 |
| Self-consistency | 25.0 |
| LLM judge | 7.8 |

## Plain RAG vs self-checking RAG (own question set)

| Pipeline | Correct | Hallucinated | Abstained | Seconds per answer |
|---|---|---|---|---|
| Plain RAG (no abstain rule) | 18 | 0 | 10 | 8.8 |
| Strict-prompt RAG, no checking | 18 | 0 | 10 | - |
| Self-checking RAG (full check, auto-correct) | 18 | 0 | 10 | 17.1 |

Charts: `roc.png`, `f1.png`, `time.png`, `distribution.png`.
