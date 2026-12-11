---
title: What Do Lightweight Hallucination Detectors for Retrieval-Augmented Generation Measure? Length, Generator, Error Type and Task on RAGTruth
authors: Muhammad Humayoon (IU05-0124-0140), Muhammad Faiq (IU05-0124-0327), Ameen Dahani (IU05-0124-0198), Bahzad Shah (IU05-0124-0233)
affiliation: AI Lab and Data Science project. Instructor: Ghulam Mohiuddin. [University and department: to be added by the authors]
keywords: retrieval-augmented generation, hallucination detection, natural language inference, faithfulness, evaluation methodology, calibration, RAGTruth
---

# Abstract

Retrieval-augmented generation (RAG) reduces but does not remove hallucination, and many deployed systems therefore check each answer after it is generated. Recent surveys describe a large and growing set of detectors, yet they rarely ask what a cheap detector actually measures on natural data. We study detectors that run on an ordinary CPU without a GPU or a hosted model: zero-shot natural language inference (NLI) over answer claims, a 3B language-model judge, retrieval confidence, and LettuceDetect, a small encoder trained on RAG answers. On 875 human-labelled RAGTruth question-answering answers, under a protocol fixed in advance, zero-shot NLI (AUROC 0.715) was not better than counting the words of the answer (0.702, p = 0.63), and a baseline that only knows which model wrote the answer reached 0.685. NLI was nevertheless not empty: added to length it raised AUROC by 0.031 (95% CI 0.012 to 0.050), and added to the generator identity by 0.063. All detectors were weakest on answers that contradict the passages (NLI 0.57, LettuceDetect 0.62) and much stronger on unsupported additions. Raw NLI scores were badly calibrated (expected calibration error 0.50), which a simple cross-fitted rescaling removed. A second preregistered study on the Summary and Data-to-text tasks {{ABSTRACT_STUDY2}} We conclude that answer length and generator identity must be reported as baselines, that results should be broken down by error type, and that scores should be calibrated before they are turned into warnings.

# I. Introduction

Large language models (LLMs) produce fluent text that is not always supported by evidence. Surveys now organise this problem into taxonomies of factuality and faithfulness errors [@huang2025; @wang2025; @lu2026], and systematic reviews count hundreds of primary studies on its causes, detection and mitigation [@abdullahi2026; @woesle2025; @rahman2026; @naser2026]. Retrieval-augmented generation (RAG) gives the model passages to read before it answers [@lewis2020] and is among the most common remedies [@ni2026], but RAG answers still add statements that the passages do not support. In RAGTruth, a corpus of RAG answers labelled by people, 43.1% of responses contain at least one such span [@niu2024].

Many systems therefore check the answer after generation. Woesle et al. found that 87.5% of the systems in their review use reactive or proactive validation of this kind, and called for modular evaluations in which the contribution of each component can be isolated [@woesle2025]. Most proposed detectors, however, need resources that a student, a school or a small office does not have: a large hosted judge [@malin2025; @khan2026], many sampled generations [@manakul2023; @rahmansic2026; @chen2026dchd], access to the generator's hidden states [@kong2026; @mlaiki2026], or a knowledge graph [@hang2025; @lecu2025; @zhang2026]. We ask what can be done on an ordinary computer, without a graphics card and without sending documents to a cloud service, and, more importantly, what the scores of such detectors actually mean.

This paper extends our earlier study of a local self-checking RAG application. That study found a flaw in how answers were cut into claims, tested a repair on 875 RAGTruth question-answering (QA) answers, and reported a mostly negative result: the repair gave a small, non-significant gain, and zero-shot NLI was not better than the number of words in the answer. A literature review of 30 recent journal articles showed several gaps that this observation opens (Section II-E). Reviews state that current metrics are limited [@rahman2026; @malin2025] but do not test detectors against trivial baselines. Taxonomies insist that hallucination is not one thing [@khan2026; @huang2025], but detectors are rarely evaluated per error type. Evaluations are often run on a single task or on synthetic, balanced data, on which F1 values near 0.97 are reported [@khan2026]. The reliability of detector scores as probabilities, and their cost on modest hardware, are seldom measured.

We address these gaps with six research questions:

- **RQ1.** How good are CPU-only detectors on natural RAG answers, compared with trivial baselines (flagging everything, answer length, number of claims)?
- **RQ2.** Does cutting list answers into self-contained claims improve NLI checking?
- **RQ3.** Do detector scores carry information beyond answer length and beyond the identity of the generating model?
- **RQ4.** Which kinds of hallucination (evident or subtle; conflict or unsupported addition) do the detectors miss?
- **RQ5.** Do the findings hold on other RAG tasks (summarisation and data-to-text)?
- **RQ6.** Are the scores calibrated, and what do the detectors cost on a CPU?

Our contributions are: (1) evidence that two trivial baselines, answer length and generator identity, each reach almost the AUROC of zero-shot NLI on natural RAG answers, together with an incremental-validity analysis showing what NLI adds beyond them; (2) a breakdown by RAGTruth error type showing that contradictions are the hardest case for every detector tested; (3) a preregistered replication on two further tasks; (4) calibration and cost measurements for CPU-only detectors; (5) a documented failure of punctuation-based claim splitting on list answers, with a repair; and (6) an open, local RAG application in which all methods can be compared. Study 1 (RQ1, RQ2) followed a protocol written before its results were seen; Study 2 (RQ5) followed a second protocol written before its scores existed; the analyses for RQ3, RQ4 and RQ6 on the Study 1 data were added afterwards and are reported as exploratory.

# II. Related Work

## A. Taxonomies and surveys

Huang et al. divide LLM hallucination into factuality errors, which contradict world knowledge, and faithfulness errors, which contradict or go beyond the given input [@huang2025]. Wang et al. survey factuality in particular [@wang2025], and Lu et al. organise causes, detection and mitigation [@lu2026]. Ji et al. distinguish intrinsic errors, which contradict the source, from extrinsic ones, which cannot be verified from it [@ji2022]. Khan et al. combine the intrinsic/extrinsic and faithfulness/factuality distinctions into a two-axis taxonomy and argue that "hallucination is not one thing" [@khan2026]. Errors in RAG answers are faithfulness errors in this sense: the reference is the retrieved context, not the world. Systematic reviews map the field [@abdullahi2026; @woesle2025; @naser2026], review fact-checking and factuality evaluation [@rahman2026], and frame hallucination as one dimension of trustworthy RAG next to safety, privacy and fairness [@ni2026].

## B. Detecting unsupported content

*Claim checking with NLI.* TRUE recommends NLI models as a starting point for factual consistency [@honovich2022]. SummaC shows that NLI suffers when premise and hypothesis differ in size and scores sentence pairs instead [@laban2021]. FActScore splits text into atomic facts [@min2023], and MiniCheck trains small checkers on synthetic errors [@tang2024]. Decomposition is not always useful: it can lower verifier accuracy [@hu2025] and interacts with added context [@wanner2025]. Zeba et al. check clinical summaries proposition by proposition against health records without an LLM and report an F1 of 0.856 [@zeba2026]; HaluCheck aims at explainable, verifiable detection in LLM responses [@heo2025].

*Trained detectors.* RAGTruth itself trains a Llama-2-13B detector [@niu2024]. LettuceDetect trains a ModernBERT token classifier on RAGTruth and marks unsupported words [@kovacs2025]; Luna fine-tunes a DeBERTa-large encoder [@belyi2024]. Yang et al. add a synonym knowledge graph to a token-level detector so that paraphrases of correct tokens are not flagged [@yang2026]. Other detectors use the generator's internals, for example graph neural networks [@kong2026] or spectral quantities [@mlaiki2026].

*Sampling and judges.* SelfCheckGPT compares an answer with other samples of the same model [@manakul2023]; DCHD treats responses that fall in low-density regions of sampled answers as hallucinations [@chen2026dchd]; SIC-AE uses self-contradiction loops and ensembles of small LLMs [@rahmansic2026]. Ragas measures faithfulness with LLM prompts [@es2023]. Malin et al. review faithfulness metrics and find that an LLM used as evaluator is usually the metric that agrees best with people [@malin2025]; strong judges have known biases [@zheng2023], and small ones are weak: Luna-2 reports an F1 of 0.43 for an untrained Llama 3.2 3B on context adherence [@goel2026]. FaithJudge gives a large judge labelled examples [@tamber2025].

## C. Preventing hallucination in RAG

Several systems improve the retrieval side. Faith-Rank re-ranks evidence by its utility for a faithful answer rather than by relevance [@wu2026]; Aftina adds a re-ranker to a domain-specific RAG system [@mohammed2025]; Decian et al. combine dynamic RAG with hybrid retrieval [@decian2026]; knowledge graphs ground medical answers [@lecu2025] and health fact-checking [@hang2025]; RE-IAG retrieves only when reasoning stalls [@sui2026]; meta-knowledge guides self-correction [@zhang2026]. FactualRAG checks claims against accredited sources and fails when retrieval coverage is weak [@chang2026]. Peng et al. show that distorted LLM-generated text in the corpus is retrieved more often and lowers answer quality [@peng2026], and Ge and Xu show that hallucinated pseudo-documents harm dense retrieval [@ge2026]. Self-RAG [@asai2023], CRAG [@yan2024] and agentic RAG [@singh2025] add critique and control loops. Small models can be adapted to industrial RAG with a few hundred examples [@pai2026], and Mala et al. separate retrieval errors from generation errors for 2B to 8B models [@mala2026].

## D. Evaluation practice

FaithBench collects cases on which detectors disagree and finds most of them near chance [@bao2025]. Chen et al. report that supervised detectors reach an F1 of 99.6 on an artificial benchmark but only 66 to 69 on natural ones [@chen2026eval]. SIRIN [@belikova2026] and Ridder et al. [@ridder2026] report response-level AUROC on RAGTruth QA for fine-tuned detectors. EAEV checks entities and numbers against the evidence [@jia2026]. Bouke includes sentence length as a baseline at span level [@bouke2026]. For RAG systems as software, Kim et al. measure how well a test suite covers the corpus [@kim2026].

## E. Gaps

Table I summarises what the reviewed work leaves open and where this paper addresses it.

| Gap in the literature | Evidence | Addressed in |
|---|---|---|
| Cheap detectors are not compared with trivial baselines | Reviews call metrics limited without testing them [@rahman2026; @malin2025] | RQ1, RQ3 |
| Generator identity as a confounder is not reported | Detector studies pool answers of several models [@niu2024; @kovacs2025] | RQ3 |
| Taxonomies are not used to evaluate detectors | Taxonomy-guided prompting gives small gains [@khan2026] | RQ4 |
| Results come from one task or synthetic, balanced data | Near-ceiling F1 on synthetic data [@khan2026; @chen2026eval] | RQ5 |
| Small judges are assumed to inherit the strength of large ones | LLM evaluators agree best with people [@malin2025] | RQ1 |
| Scores are thresholded without checking calibration | Reliability discussed, probabilities not checked [@ni2026] | RQ6 |
| Cost is reported for GPUs or generators, not CPU detectors | Cost per GPU hour [@pai2026]; many LLM calls [@rahmansic2026] | RQ6 |

# III. The Application

Our application runs on one computer. Documents are cut into chunks of about 900 characters, embedded with bge-small [@xiao2024] and searched by vectors and by BM25 keywords; the two result lists are merged by reciprocal rank fusion, and a cross-encoder selects three passages. Llama 3.2 3B [@grattafiori2024] answers through Ollama with a prompt that requires citations and an explicit "I don't know" when the passages do not contain the answer. A LangGraph loop then checks the answer and labels it Safe, Check or Risky; optionally, a risky answer starts a new search with a rewritten question, and the system abstains after two failed attempts. The detection methods are:

- **NLI.** The passages are cut into windows of three sentences. Each claim is compared with the six most similar windows by DeBERTa-v3-base [@he2023] trained on MNLI, FEVER and ANLI. The claim risk is one minus the highest entailment probability; a claim that one of the three nearest windows contradicts with probability 0.9 or more, while no window entails it, takes the contradiction probability if that is higher. The answer risk is the highest claim risk.
- **Self-consistency.** Further samples of the same model are compared with the answer by NLI [@manakul2023].
- **Judge.** The same 3B model reads the passages and the numbered claims and returns a yes/no verdict per claim.
- **Retrieval confidence.** One minus the re-ranker relevance of the best passage; it never reads the answer.
- **LettuceDetect (base).** A claim takes the highest confidence (at least 0.5) of any unsupported span that overlaps it [@kovacs2025].

The scores are combined by a weighted mean whose weights are tuned on labelled data. Because a method with weight zero cannot change the score, the application skips such methods; this made checking three to six times faster without changing any score.

# IV. Cutting Answers into Claims

A punctuation-based splitter treats the number "2." at the start of a list item as a sentence, and NLI naturally finds no support for it. We compare four ways to cut an answer: *Naive* cuts at sentence punctuation only; *Lines* keeps each list item whole, joins a list number to its text and drops the line that introduces a list; *Short* is the same, but an item of up to eight words is read together with the line above the list, so that "Two weeks" becomes a statement about its subject; *Always* adds the line above to every item. The application uses *Short*. The problem is frequent: of the 875 QA test answers, 304 contain two or more list items, and these contain 94 of the 160 hallucinated answers. Naive splitting produced 943 pieces without a single letter in 206 answers, and NLI gave 617 of them a risk of 0.5 or more.

# V. Method

## A. Data

All data come from RAGTruth [@niu2024], whose answers were written by six LLMs (GPT-4, GPT-3.5, Llama-2 7B/13B/70B chat and Mistral-7B-Instruct) and annotated at span level with four types: evident or subtle *conflict* with the source, and evident or subtle *baseless information* not found in it. An answer is positive if annotators marked at least one span.

*Study 1 (QA).* The test part contains all 875 good-quality answers of the QA test split (160 hallucinated, 150 questions). A development part of 300 training-split answers (98 hallucinated, no shared question) was used only to look at the ways of cutting claims. Contexts were limited to 1,500 words; no test context was longer.

*Study 2 (Summary and Data2txt).* Good-quality answers of the test split for news summarisation and for data-to-text generation from structured business data with customer reviews, in a random order fixed by seed 42. The sample size was fixed from a timing run, before any score was computed: {{N_SUMMARY}} Summary answers (all) and {{N_DATA2TXT}} Data2txt answers (the first of the fixed order). The Data2txt context is the structured record written as text. Hallucination is more frequent here than in QA: {{RATES_STUDY2}}

For comparison we also report our earlier mixed test set of 139 answers: our own fictional company handbook (46 answers, 28 with false answers that we wrote), TruthfulQA [@lin2022], HotpotQA [@yang2018] and a RAGTruth sample, balanced by label.

## B. Detectors and baselines

The detectors are those of Section III, with *Short* claims. Self-consistency was not used in the studies: the answers come from other models, so samples from our Llama would measure agreement between models, not the consistency of the generator. Because of its cost, the judge ran on the first 200 QA answers of a random order. The baselines are flagging every answer, the number of words, the number of claims and, new in this version, the *generator prior*: the hallucination rate of the model that wrote the answer, estimated on the other folds.

## C. Statistics

AUROC is the main measure because it does not depend on a threshold or on the rate of hallucination. Several answers share one question or source document, so all 95% intervals and two-sided p values come from a cluster bootstrap that resamples sources (2,000 draws), paired when two methods are compared on the same answers. F1 uses thresholds from five-fold cross-fitting over sources: a threshold is chosen on four folds and applied to the fifth. To ask whether a detector adds information beyond a baseline (RQ3), we fit cross-fitted logistic regressions with the baseline alone (log of the word count, or one-hot generator) and with the baseline plus the detector score, and compare the out-of-fold AUROC of the two with the paired bootstrap. Calibration (RQ6) is measured by the expected calibration error (ECE, ten equal-width bins) and the Brier score, on the raw score and after cross-fitted Platt scaling. Analyses by error type compare the answers that contain a given type with all non-hallucinated answers; one answer can contain several types.

## D. Protocols

Study 1 followed a protocol written on 1 December 2026, before its results were seen; its primary analysis was the AUROC of NLI with *Short* against *Naive*. Study 2 followed a second protocol, committed to the project repository on 11 December 2026 before any of its scores existed, with three hypotheses: H1, the AUROC difference between NLI and word count includes zero on each task; H2, LettuceDetect beats NLI on each task; H3, NLI is weaker on Data2txt than on Summary. The analyses of RQ3, RQ4 and RQ6 on Study 1 data were defined in the second protocol after the Study 1 results were known and are exploratory. We did not correct for multiple comparisons; intervals are reported throughout.

# VI. Results

## A. RQ1: Detectors and trivial baselines on QA

Table II and Fig. 1 show the QA results. LettuceDetect, which was trained on the training split of the same corpus, is clearly best (AUROC 0.824). With its default rule (any flagged span) it reached an F1 of 0.65, close to the 0.655 published for the base model [@kovacs2025], which suggests that our data handling is comparable. Zero-shot NLI reached 0.715 and an F1 of 0.39, where flagging everything gives 0.31. Retrieval confidence was close to chance. The difference between NLI and the word count was +0.012 (95% CI -0.037 to 0.062, p = 0.63). The generator prior alone reached 0.685 (0.647 to 0.723). An exploratory weighted mix of NLI, LettuceDetect and retrieval, with weights chosen on four folds and tested on the fifth, gave LettuceDetect 0.9 of the weight in every fold and reached 0.854 (+0.030 over LettuceDetect, 0.006 to 0.053, p = 0.01); without LettuceDetect all weight went to NLI. On the 200 judged answers (42 hallucinated) the 3B judge had an AUROC of 0.565 (0.496 to 0.632), an interval that includes chance; on the same answers NLI had 0.748, words 0.727 and LettuceDetect 0.871. In 20 of the 200 replies the number of verdicts did not match the number of claims.

TABLE: QA test answers (875, 160 hallucinated). F1 is cross-fitted. * = trained on RAGTruth.
| Method | AUROC | 95% CI | P | R | F1 |
|---|---|---|---|---|---|
| LettuceDetect* | 0.824 | 0.781-0.866 | 0.73 | 0.63 | 0.68 |
| NLI, Short | 0.715 | 0.673-0.757 | 0.30 | 0.56 | 0.39 |
| NLI, Naive | 0.704 | 0.660-0.746 | 0.28 | 0.54 | 0.37 |
| Words (baseline) | 0.702 | 0.657-0.748 | 0.31 | 0.48 | 0.38 |
| Generator prior (baseline) | 0.685 | 0.647-0.723 | - | - | - |
| Claims (baseline) | 0.666 | 0.618-0.715 | 0.28 | 0.56 | 0.37 |
| Retrieval confidence | 0.528 | 0.474-0.584 | 0.18 | 1.00 | 0.31 |
| Flag all (baseline) | 0.500 | - | 0.18 | 1.00 | 0.31 |

![AUROC on the 875 QA test answers. Grey: baselines that never compare the answer with the passages. * = trained on RAGTruth.](fig_qa_auroc.png)

## B. RQ2: List-aware claims

The primary result of Study 1 is negative. *Short* changed AUROC by +0.011 (95% CI -0.010 to 0.034, p = 0.33); without the 40 answers that had been part of our first evaluation it was +0.008 (p = 0.48). Within list answers the gain was +0.032 with the maximum over claims (p = 0.14) and +0.070 with the mean (0.024 to 0.117, p = 0.005), but on the 128 development lists the gain with the mean was only +0.014 (p = 0.66). We therefore treat the list effect as a hypothesis for new data. The repair still matters to users: it removes claims without meaning, and correct list answers in our application changed from Risky to Safe in two of the three cases we tried.

## C. RQ3: Beyond length and generator

Length and generator are strong because hallucination is concentrated in long answers of particular models (Table III): the three Llama-2 models wrote the longest answers (121 to 162 words on average) and 123 of the 160 hallucinated ones, while GPT-4 hallucinated once in 150 answers. A detector that scores long answers of weak models as risky will look good without reading the passages.

Even so, NLI is not empty. Within terciles of answer length its AUROC stayed between 0.645 and 0.673 (Table IV). Added to the log word count in a cross-fitted logistic regression, it raised AUROC from 0.697 to 0.728 (+0.031, 95% CI 0.012 to 0.050, p = 0.002); added to the generator identity, from 0.685 to 0.748 (+0.063, 0.040 to 0.086). LettuceDetect added far more: +0.147 over length and +0.188 over the generator. Within the four generators with at least ten hallucinated answers, NLI ranged from 0.590 (Llama-2-7B) to 0.788 (Mistral-7B), while LettuceDetect stayed between 0.755 and 0.845.

TABLE: QA answers by generator. AUROC with 95% CI; not computed below ten hallucinated answers.
| Generator | n | Hal. | Mean words | NLI | Lettuce Detect | Words |
|---|---|---|---|---|---|---|
| GPT-4 | 150 | 1 | 96.9 | - | - | - |
| GPT-3.5 | 141 | 5 | 71.0 | - | - | - |
| Mistral-7B | 136 | 31 | 97.0 | 0.788 (0.681-0.885) | 0.845 (0.757-0.925) | 0.731 (0.620-0.835) |
| Llama-2-7B | 149 | 52 | 161.6 | 0.590 (0.489-0.688) | 0.755 (0.668-0.832) | 0.570 (0.469-0.671) |
| Llama-2-13B | 150 | 36 | 133.0 | 0.627 (0.524-0.730) | 0.840 (0.757-0.917) | 0.671 (0.566-0.769) |
| Llama-2-70B | 149 | 35 | 120.9 | 0.629 (0.526-0.727) | 0.820 (0.729-0.901) | 0.549 (0.435-0.666) |

TABLE: Incremental validity on QA (cross-fitted logistic regression, out-of-fold AUROC).
| Model | AUROC | Gain | 95% CI of gain |
|---|---|---|---|
| log words | 0.697 | - | - |
| log words + NLI | 0.728 | +0.031 | 0.012 to 0.050 |
| log words + LettuceDetect | 0.844 | +0.147 | 0.106 to 0.186 |
| generator | 0.685 | - | - |
| generator + words | 0.756 | +0.070 | 0.037 to 0.104 |
| generator + NLI | 0.748 | +0.063 | 0.040 to 0.086 |
| generator + LettuceDetect | 0.873 | +0.188 | 0.144 to 0.231 |
| NLI within short / middle / long thirds | 0.656 / 0.645 / 0.673 | - | - |

## D. RQ4: Which hallucinations are missed

Table V and Fig. 2 break the QA results down by error type. Unsupported additions were the easiest case: against all correct answers, NLI reached 0.746 on answers with evident baseless information (109 answers) and 0.715 on subtle baseless information (40), and LettuceDetect 0.882 and 0.861. Answers that contradict the passages were the hardest for every method: on the 26 answers with an evident conflict NLI reached only 0.569 (0.471 to 0.671), LettuceDetect 0.624 and the word count 0.578. The test split contains no answer with a subtle conflict. This is unexpected for NLI, which is trained to recognise contradiction, and we return to it in Section VII.

TABLE: AUROC by RAGTruth error type on QA (answers with the type against all 715 correct answers) and share flagged at the cross-fitted threshold.
| Error type | n | NLI | Lettuce Detect | Words | Flagged, NLI | Flagged, Lettuce |
|---|---|---|---|---|---|---|
| Evident conflict | 26 | 0.569 | 0.624 | 0.578 | 42% | 27% |
| Evident baseless info | 109 | 0.746 | 0.882 | 0.749 | 58% | 73% |
| Subtle baseless info | 40 | 0.715 | 0.861 | 0.696 | 58% | 73% |
| Subtle conflict | 0 | - | - | - | - | - |

![AUROC by error type on QA. Contradictions are the hardest case for every detector.](fig_types.png)

## E. RQ5: Summary and data-to-text (Study 2)

{{STUDY2_TEXT}}

{{STUDY2_TABLE}}

![AUROC with 95% intervals by task. Study 2 tasks were scored under a protocol fixed before the runs.](fig_tasks.png)

## F. RQ6: Calibration and cost

Raw NLI risks are not probabilities. On QA their mean was 0.685 while only 18.3% of answers were hallucinated, so the expected calibration error was 0.504 and the Brier score 0.479 (Fig. 4). Cross-fitted Platt scaling reduced the ECE to 0.009 and the Brier score to 0.142 without changing the ranking. LettuceDetect was better calibrated out of the box (ECE 0.120, Brier 0.118; after scaling 0.023 and 0.096). {{CALIB_STUDY2}}

On our CPU, with other programs running, the median time per answer was 0.7 s for LettuceDetect and 8.6 s for the judge on QA; {{COST_STUDY2}}

![Reliability of NLI and LettuceDetect scores on QA, raw and after cross-fitted Platt scaling.](fig_calibration.png)

## G. Easy and natural test sets

Our earlier mixed test set had suggested a strong detector. On its 64-answer test half NLI had an F1 of 0.86 and an AUROC of 0.93, and on our own handbook questions the AUROC was 0.99. Table VII shows how the same NLI method falls on natural data. AUROC can be compared across sets with different rates of hallucination more fairly than F1, and it dropped from near-perfect on hand-written false answers to 0.715 on natural QA answers.

TABLE: AUROC of NLI and LettuceDetect by test set.
| Test set | Answers | Halluc. | NLI | LettuceDetect |
|---|---|---|---|---|
| Own handbook (hand-written errors) | 46 | 28 | 0.99 | 0.88 |
| TruthfulQA | 30 | 15 | 0.94 | 0.71 |
| RAGTruth sample (balanced) | 40 | 20 | 0.81 | 0.93 |
| HotpotQA | 23 | 5 | 0.48 | 0.47 |
| RAGTruth QA, all test | 875 | 160 | 0.715 | 0.824 |
{{EASY_TABLE_ROWS}}

# VII. Discussion

**Report trivial baselines.** On natural RAG answers, a detector that reads the passages must be compared with detectors that do not. The number of words and the identity of the generating model each reached almost the AUROC of zero-shot NLI, because hallucination is concentrated in long answers of weaker models. Pooled AUROC therefore mixes two things: the detector's ability to read the passages and the fact that its score grows with length and differs between generators. The incremental analysis separates them: NLI adds a small but reliable amount (+0.031 over length), a trained encoder a large one (+0.147). We recommend that papers report the word count, the number of claims and, when answers come from several models, a generator prior, and that they report the gain over these baselines, not only the pooled AUROC. This is a concrete form of the ablation-friendly evaluation that Woesle et al. ask for [@woesle2025].

**Small judges are not large judges.** Reviews find that LLM evaluators agree best with people [@malin2025], but that evidence comes mostly from large models. Our 3B judge was near chance and often returned the wrong number of verdicts, in line with the low untrained F1 reported for Llama 3.2 3B [@goel2026]. Under a CPU budget, a small trained encoder was both the most accurate and the cheapest checker.

**Contradictions are the hard case.** NLI models are trained to recognise contradiction, yet they were weakest on answers that contradict the passages. A possible reason is in the structure of RAG errors: a conflict typically changes one detail, such as a number, a date or a name, inside an answer whose other claims are supported. Length also helps less here: the word count separated answers with conflicts from correct answers with an AUROC of only 0.578, against 0.749 for answers with baseless additions, so a detector cannot lean on length for this type. Paraphrase also makes the nearest passage window look neutral rather than contradictory, a failure that synonym-aware detectors try to avoid [@yang2026]. Entity- and number-level checks [@jia2026] or proposition-level numeric tests [@zeba2026] are promising complements. Taxonomies [@khan2026; @huang2025] are useful not only for prompting but for evaluation: a single pooled score hides the weakest category.

**Calibrate before warning users.** An application that shows "Risky" when the raw NLI risk exceeds 0.5 would warn about most correct answers. A one-parameter rescaling fitted on labelled data removed almost all calibration error. Thresholds in applications should be chosen on calibrated scores or on labelled data from the target domain.

**Task matters.** {{DISCUSSION_TASKS}}

**Practical guidance.** For a local RAG application without a GPU we would (1) use a small trained encoder such as LettuceDetect as the main checker, (2) keep NLI as an explainable second opinion at claim level, (3) calibrate scores on a few hundred labelled answers from the target domain, (4) drop methods whose weight is zero, and (5) show users which sentence is unsupported rather than a single label.

# VIII. Threats to Validity

*Construct validity.* Labels are RAGTruth's human span annotations; an answer counts as positive if any span is marked, so long answers have more chances to be positive by construction, which is part of why length is strong. *Internal validity.* We had limited earlier contact with test data: 40 Study 1 test answers were part of our first evaluation, and the list problem was noticed partly by reading four test answers; the primary result is repeated without the 40. The analyses of RQ3, RQ4 and RQ6 on QA data were defined after the Study 1 results and are exploratory; no correction for multiple comparisons was applied. *External validity.* All tasks come from one corpus, one language and six generators of 2023; LettuceDetect was trained on the training split of the same corpus, so its results are in-domain; we used one NLI model and one 3B judge, and windows, thresholds and the eight-word rule were fixed in the application, not searched. Study 2 used a sample of {{N_DATA2TXT}} Data2txt answers for reasons of time. The labels of our own mixed test set and of HotpotQA come from text matching, not from human reading. *Literature.* The 30 journal articles were checked against Crossref and read at the level of their abstracts; for five of them the abstract was not accessible, and we cite those only for what their titles state.

# IX. Conclusion

On natural RAG answers, cheap hallucination detectors must beat cheap baselines, and zero-shot NLI barely does: answer length and the identity of the generating model each come close to it, although NLI adds a small, reliable amount beyond them. A small encoder trained on RAG answers was clearly better, faster and better calibrated. Every detector was weakest on answers that contradict their sources. {{CONCLUSION_STUDY2}} Easy, balanced test sets hid all of this. Future work should test the detectors outside RAGTruth and on newer generators, add entity- and number-level checks for contradictions, collect a second annotation of our own test set, and test the list effect on new data.

# Reproducibility

The application, both protocols, all scores and the scripts that compute every number in this paper are in the public repository github.com/muhammad-humayun/Hallucination-Detection-RAG (docs/paper, eval/paper_nli.py, eval/paper_report.py, eval/paper_v2.py, eval/paper_v2_report.py, eval/results/paper). The seed is 42.

# Use of AI Assistance

An AI assistant (Claude, Anthropic) helped to write the code, run the experiments, check the references against Crossref and draft this text. The authors must check the code, the numbers and the references, and must adapt this statement to the rules of their university and venue before submission.
