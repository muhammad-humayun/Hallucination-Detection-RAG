# Evaluation results

139 answers scored (75 to tune, 64 to test). Abstentions ("I don't know") are left out because there is nothing to check.

## Detector quality on the test half

| Method | Precision | Recall | F1 | AUROC | Threshold |
|---|---|---|---|---|---|
| NLI claim check | 0.82 | 0.90 | 0.86 | 0.93 | 0.93 |
| LettuceDetect | 0.85 | 0.71 | 0.77 | 0.84 | 0.62 |
| Retrieval confidence | 0.48 | 1.00 | 0.65 | 0.54 | 0.00 |
| Self-consistency | 0.69 | 0.81 | 0.75 | 0.88 | 0.67 |
| LLM judge | 0.61 | 0.90 | 0.73 | 0.68 | 1.00 |
| Proposal formula (0.5/0.3/0.2) | 0.78 | 0.90 | 0.84 | 0.92 | 0.71 |
| Combined, all 5 (tuned) | 0.86 | 0.81 | 0.83 | 0.93 | 0.60 |
| Combined, proposal 4 (tuned) | 0.72 | 0.90 | 0.80 | 0.93 | 0.69 |
| Combined, quick 2 (tuned) | 0.82 | 0.90 | 0.86 | 0.92 | 0.75 |
| Combined, proposal 3 (tuned) | 0.72 | 0.90 | 0.80 | 0.92 | 0.69 |

Tuned weights:

- **Combined, all 5 (tuned):** nli 0.2, lettuce 0.3, retrieval 0.1, consistency 0.3, judge 0.1. 95% interval: F1 0.72-0.93, AUROC 0.86-0.98.
- **Combined, proposal 4 (tuned):** nli 0.7, retrieval 0.1, judge 0.2. 95% interval: F1 0.68-0.89, AUROC 0.85-0.98.
- **Combined, quick 2 (tuned):** nli 0.8, retrieval 0.2. 95% interval: F1 0.77-0.94, AUROC 0.85-0.98.
- **Combined, proposal 3 (tuned):** nli 0.7, judge 0.3. 95% interval: F1 0.68-0.89, AUROC 0.85-0.98.

## AUROC by dataset (all examples)

| Dataset | n | hallucinated | NLI claim check | LettuceDetect | Retrieval confidence | Self-consistency | LLM judge | Combined |
|---|---|---|---|---|---|---|---|---|
| hotpot | 23 | 5 | 0.48 | 0.47 | 0.43 | 0.29 | 0.46 | 0.42 |
| own | 46 | 28 | 0.99 | 0.88 | 0.65 | 1.0 | 0.97 | 1.0 |
| ragtruth | 40 | 20 | 0.81 | 0.93 | 0.58 | 0.5 | 0.48 | 0.94 |
| truthfulqa | 30 | 15 | 0.94 | 0.71 | 0.5 | 0.88 | 0.63 | 0.95 |

## Faithfulness (RAGAS definition, judged by Llama 3.2)

Share of an answer's sentences that the judge finds supported by the context. Computed with our own judge prompt, not with the `ragas` library.

| Dataset | Supported answers | Hallucinated answers |
|---|---|---|
| hotpot | 0.84 | 0.8 |
| own | 0.94 | 0.0 |
| ragtruth | 0.72 | 0.73 |
| truthfulqa | 0.27 | 0.0 |

## Seconds per answer (CPU)

| Method | Seconds |
|---|---|
| NLI claim check | 3.2 |
| LettuceDetect | 0.8 |
| Retrieval confidence | 0.1 |
| Self-consistency | 24.5 |
| LLM judge | 8.0 |

## Plain RAG vs self-checking RAG (own question set)

| Pipeline | Correct | Hallucinated | Abstained | Seconds per answer |
|---|---|---|---|---|
| Plain RAG (no abstain rule) | 18 | 0 | 10 | 8.8 |
| Strict-prompt RAG, no checking | 18 | 0 | 10 | - |
| Self-checking RAG (full check, auto-correct) | 18 | 0 | 10 | 17.1 |

Charts: `roc.png`, `f1.png`, `time.png`, `distribution.png`.
