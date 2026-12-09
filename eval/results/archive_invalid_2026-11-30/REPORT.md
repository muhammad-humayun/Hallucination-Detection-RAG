# Evaluation results

42 answers scored (24 to tune, 18 to test). Abstentions ("I don't know") are left out because there is nothing to check.

## Detector quality on the test half

| Method | Precision | Recall | F1 | AUROC | Threshold |
|---|---|---|---|---|---|
| NLI claim check | 0.78 | 1.00 | 0.88 | 1.00 | 0.89 |
| LettuceDetect | 0.39 | 1.00 | 0.56 | 0.93 | 0.00 |
| Retrieval confidence | 0.39 | 1.00 | 0.56 | 0.62 | 0.00 |
| Self-consistency | 1.00 | 1.00 | 1.00 | 1.00 | 0.88 |
| LLM judge | 0.58 | 1.00 | 0.74 | 0.77 | 1.00 |
| Proposal formula (0.5/0.3/0.2) | 1.00 | 0.71 | 0.83 | 1.00 | 0.98 |
| Combined, all 5 (tuned) | 1.00 | 1.00 | 1.00 | 1.00 | 0.87 |
| Combined, fast 3 (tuned) | 1.00 | 1.00 | 1.00 | 1.00 | 0.70 |
| Combined, proposal 3 (tuned) | 1.00 | 1.00 | 1.00 | 1.00 | 0.87 |

Tuned weights:

- **Combined, all 5 (tuned):** nli 0.1, consistency 0.9. 95% interval: F1 1.0-1.0, AUROC 1.0-1.0.
- **Combined, fast 3 (tuned):** nli 0.7, lettuce 0.1, retrieval 0.2. 95% interval: F1 1.0-1.0, AUROC 1.0-1.0.
- **Combined, proposal 3 (tuned):** nli 0.1, consistency 0.9. 95% interval: F1 1.0-1.0, AUROC 1.0-1.0.

## AUROC by dataset (all examples)

| Dataset | n | hallucinated | NLI claim check | LettuceDetect | Retrieval confidence | Self-consistency | LLM judge | Combined |
|---|---|---|---|---|---|---|---|---|
| hotpot | 8 | 1 | 0.43 | 0.43 | 0.86 | 0.57 | 0.29 | 0.71 |
| own | 18 | 9 | 1.0 | 0.72 | 0.5 | 1.0 | 1.0 | 1.0 |
| ragtruth | 8 | 3 | 0.87 | 0.83 | 0.57 | 0.8 | 0.33 | 0.8 |
| truthfulqa | 8 | 4 | 1.0 | 0.75 | 0.5 | 1.0 | 0.5 | 1.0 |

## Faithfulness (RAGAS definition, judged by Llama 3.2)

Share of an answer's sentences that the judge finds supported by the context. Computed with our own judge prompt, not with the `ragas` library.

| Dataset | Supported answers | Hallucinated answers |
|---|---|---|
| hotpot | 0.74 | 1.0 |
| own | 1.0 | 0.0 |
| ragtruth | 0.67 | 0.81 |
| truthfulqa | 0.0 | 0.0 |

## Seconds per answer (CPU)

| Method | Seconds |
|---|---|
| NLI claim check | 4.1 |
| LettuceDetect | 1.1 |
| Retrieval confidence | 0.1 |
| Self-consistency | 23.6 |
| LLM judge | 7.2 |

## Plain RAG vs self-checking RAG (own question set)

| Pipeline | Correct | Hallucinated | Abstained | Seconds per answer |
|---|---|---|---|---|
| Plain RAG (no abstain rule) | 18 | 0 | 10 | 7.7 |
| Self-checking RAG | 18 | 0 | 10 | 11.7 |

Charts: `roc.png`, `f1.png`, `time.png`, `distribution.png`.
