---
title: Reading the Passages or Counting the Words? What Lightweight Hallucination Detectors Measure in Retrieval-Augmented Generation
authors: Muhammad Humayoon (IU05-0124-0140), Muhammad Faiq (IU05-0124-0327), Ameen Dahani (IU05-0124-0198), Bahzad Shah (IU05-0124-0233)
affiliation: AI Lab and Data Science project. Instructor: Ghulam Mohiuddin. [University and department: to be added by the authors]
keywords: retrieval-augmented generation, hallucination detection, natural language inference, evaluation methodology, shortcut baselines, calibration, RAGTruth
---

# Abstract

A retrieval-augmented generation (RAG) system can still write sentences that its passages do not support, so many systems check the answer before showing it. We built such a checker to run on an ordinary CPU and found that it looked excellent on a test set we had written ourselves (AUROC 0.93) and far weaker on answers labelled by people. This paper asks what the scores of cheap detectors actually measure. On 875 human-labelled question-answering answers from RAGTruth, zero-shot natural language inference (NLI) over answer claims reached an AUROC of 0.715, the word count of the answer 0.702, and a rule that knows only which model wrote the answer 0.685. NLI was not empty: it added 0.031 (95% CI 0.012 to 0.050) to a model that already knew the length and 0.063 to one that knew the generator, while a small encoder trained on RAG answers added 0.147 and 0.188. Every detector we tested was weakest on answers that contradict the passages (NLI 0.57) and strongest on unsupported additions (0.75). Raw NLI risks were badly calibrated (expected calibration error 0.50), which a one-parameter rescaling repaired. {{ABSTRACT_STUDY2}} We argue that hallucination detectors for RAG should be reported against length and generator baselines, broken down by error type, and calibrated before their scores are turned into warnings.

# I. Introduction

Retrieval-augmented generation [@lewis2020] lets a language model answer from passages instead of from memory, and it is now one of the most common ways to reduce hallucination [@ni2026; @huang2025]. It does not remove the problem. In RAGTruth, a corpus of RAG answers written by six models and annotated by people, 43.1% of the responses contain at least one span that the passages do not support [@niu2024]. Systems therefore add a second step that checks the answer after it is written; in a review of the literature, 87.5% of the systems studied used validation of this kind [@woesle2025].

Our own interest in the problem was practical. We built a small RAG assistant that runs on one computer, without a graphics card and without sending documents to a cloud service, and that labels every answer Safe, Check or Risky. Its main checker cuts the answer into claims and asks a natural language inference (NLI) model whether the retrieved passages entail each one. On a test set that we assembled ourselves, half of it with false answers we had written by hand, this checker reached an AUROC of 0.93. On RAGTruth it reached 0.715. More uncomfortable was the next number we computed: the word count of the answer, which never looks at the passages, reached 0.702.

This observation is not entirely new, and the way it is not new is instructive. Ji et al., in the survey that set much of the vocabulary of the field, closed their discussion of metrics with a list of open problems: metrics should separate intrinsic errors, which contradict the source, from extrinsic ones, which cannot be verified from it; they should generalise across tasks; and verification models were known to be fragile with numbers and negation [@ji2022]. Since then, detectors have multiplied [@abdullahi2026; @lu2026; @naser2026], and a small body of work has started to question how they are evaluated. Janiak et al. showed that, for uncertainty-based detectors in question answering, labels derived from ROUGE inflate reported performance and that simple length heuristics can rival complex methods [@janiak2025]. Santilli et al. showed how length biases in the labels and in the detectors interact and distort rankings [@santilli2025]. On RAGTruth itself, Dubanowska et al. found that much of the reported performance of representation-based detectors comes from a spurious correlation in the data [@dubanowska2025], and Rathmayr et al. noted that pooling answers from generators with very different hallucination rates makes the ranking task easier than it looks [@rathmayr2026].

These studies point at the same weakness, but they leave a practical question open. They concern uncertainty methods, hidden-state probes and GPU-sized detectors. The detectors a student, a school or a small office can actually run are different: zero-shot NLI, small trained encoders, a small local language model used as a judge. For these we do not know how much of their pooled score is reading the passages and how much is answer length and generator identity; we do not know which kinds of error they miss, which is the fine-grained view Ji et al. asked for; and we do not know whether their scores can be read as probabilities, or what they cost on a CPU.

We address this with six research questions:

- **RQ1.** How do CPU-only detectors compare with trivial baselines (flagging every answer, answer length, number of claims, generator identity) on natural RAG answers?
- **RQ2.** Does cutting list answers into self-contained claims improve NLI checking?
- **RQ3.** Do detector scores carry information beyond answer length and beyond the identity of the model that wrote the answer?
- **RQ4.** Which kinds of hallucination do the detectors miss: contradictions of the source or unsupported additions, evident or subtle?
- **RQ5.** Do the findings hold on other RAG tasks, namely news summarisation and data-to-text generation?
- **RQ6.** Are the detector scores calibrated, and what does each detector cost on a CPU?

Two of these were tested under protocols written in advance. Study 1 (RQ1 and RQ2, QA) followed a protocol fixed before its results were seen. Study 2 (RQ5, Summary and Data2txt) followed a second protocol that was committed to our public repository before any of its scores existed, with three stated hypotheses. The analyses for RQ3, RQ4 and RQ6 on the Study 1 data were designed after its results were known, and we report them as exploratory.

The paper makes five contributions. First, it gives an incremental-validity analysis of CPU detectors: instead of comparing pooled AUROC alone, it asks what each detector adds to models that already know the answer length or the generator. Second, it introduces the generator prior, the out-of-fold hallucination rate of the model that wrote the answer, as an explicit baseline. Third, it compares zero-shot and trained detectors across RAGTruth's four error types at the level of whole answers. Fourth, it reports calibration and CPU cost for the same detectors on the same data. Fifth, it documents a simple failure of punctuation-based claim splitting on list answers, with a repair, inside an open application in which all of these methods can be compared.

# II. Background and Related Work

## A. What counts as a hallucination in RAG

Ji et al. separate intrinsic hallucinations, output that contradicts the source, from extrinsic ones, output that the source can neither support nor contradict [@ji2022]. Huang et al. later recast the field for large language models as factuality errors, measured against the world, and faithfulness errors, measured against the given input [@huang2025]; Wang et al. survey the factuality side [@wang2025], and Khan et al. combine both distinctions in a two-axis taxonomy whose title, "hallucination is not one thing", states their main argument [@khan2026]. In RAG the reference is the retrieved passage, so the errors of interest are faithfulness errors. RAGTruth labels them in four types that map onto Ji et al.'s distinction: *conflicts* with the source are intrinsic errors and *baseless information* is extrinsic, and each comes in an evident and a subtle form [@niu2024]. Broad reviews place this problem among other concerns of trustworthy RAG such as privacy and fairness [@ni2026], survey factuality evaluation and fact-checking [@rahman2026], and map causes, detection and mitigation [@abdullahi2026; @woesle2025; @naser2026; @lu2026].

## B. Detectors

The oldest line of work uses NLI. TRUE found NLI models a strong default for factual consistency [@honovich2022], although off-the-shelf NLI transfers poorly when premise and hypothesis differ much in length, which SummaC addresses by scoring sentence pairs [@laban2021]. FActScore splits text into atomic facts [@min2023] and MiniCheck trains small checkers on synthetic errors [@tang2024]; whether splitting helps depends on how it is done [@hu2025; @wanner2025]. Zeba et al. check clinical summaries proposition by proposition without an LLM and report an F1 of 0.856 [@zeba2026], and HaluCheck aims at explainable, verifiable checking of LLM responses [@heo2025].

A second line trains detectors on labelled RAG answers. RAGTruth fine-tunes Llama-2-13B [@niu2024]; LettuceDetect trains a ModernBERT token classifier that marks unsupported words [@kovacs2025]; Luna fine-tunes a DeBERTa-large encoder [@belyi2024]; Yang et al. add a synonym knowledge graph so that paraphrased correct tokens are not flagged [@yang2026]; Yamada and Arase predict masked answer tokens from the input and treat tokens that cannot be predicted as hallucinated [@yamada2026]. Other detectors read the generator's internal states [@kong2026; @mlaiki2026] or those of a separate observer model [@rathmayr2026].

A third line samples or asks. SelfCheckGPT compares an answer with further samples of the same model [@manakul2023]; DCHD clusters sampled responses and treats low-density ones as hallucinated [@chen2026dchd]; SIC-AE uses self-contradiction loops and ensembles of small LLMs [@rahmansic2026]. Ragas scores faithfulness with LLM prompts [@es2023]. Reviews of faithfulness metrics find that an LLM used as an evaluator agrees best with people [@malin2025], but large judges have known biases [@zheng2023], and small untrained ones are weak: Luna-2 reports an F1 of 0.43 for Llama 3.2 3B on context adherence [@goel2026]. FaithJudge gives a large judge labelled examples to imitate [@tamber2025].

## C. Preventing hallucination on the retrieval side

Many systems work on the evidence instead of the answer. Faith-Rank re-ranks passages by their usefulness for a faithful answer [@wu2026]; Aftina adds a re-ranker to a domain RAG system [@mohammed2025]; Decian et al. combine dynamic RAG with hybrid retrieval [@decian2026]; knowledge graphs ground medical answers [@lecu2025] and fact-checking [@hang2025]; RE-IAG retrieves only when reasoning stalls [@sui2026]; meta-knowledge guides self-correction [@zhang2026]; FactualRAG checks claims against accredited fact-checking sources [@chang2026]. Retrieval can also introduce errors: distorted LLM-written text in a corpus is retrieved more often and lowers answer quality [@peng2026], and hallucinated pseudo-documents harm dense retrieval [@ge2026]. Self-RAG [@asai2023], CRAG [@yan2024] and agentic RAG [@singh2025] add critique and control loops. Small models can be adapted to industrial RAG with a few hundred examples [@pai2026], and Mala et al. separate retrieval errors from generation errors for models of 2B to 8B parameters [@mala2026].

## D. How detectors are evaluated

Evaluation practice has drawn criticism from several directions. Detectors reach near-perfect scores on synthetic or balanced data and much lower ones on natural answers: Chen et al. report an F1 of 99.6 on an artificial benchmark against 66 to 69 on natural ones [@chen2026eval], and Khan et al. report synthetic F1 near 0.97 [@khan2026]. FaithBench collects the summaries on which detectors disagree and finds most detectors near chance on them [@bao2025]. Shortcuts are a second problem. Janiak et al. find that length heuristics can rival uncertainty-based detectors [@janiak2025], Santilli et al. trace distorted rankings to length biases shared by labels and detectors [@santilli2025], and Bouke includes sentence length as a baseline for span detection [@bouke2026]. On RAGTruth, Dubanowska et al. attribute much of the performance of state-of-the-art representation-based detectors to a spurious correlation in the data [@dubanowska2025]. Rathmayr et al. report that length alone ranks RAGTruth responses with an AUROC of 0.664 overall, 0.712 on QA but only 0.515 on summarisation and 0.482 on data-to-text, and that their pooled AUROC exceeded the average over generators by 0.028 because hallucination rates differ so much between generators [@rathmayr2026]. On the side of cost, Faujdar and Kadvani benchmark CPU-feasible detectors, including a DeBERTa NLI model, on the HaluEval benchmark [@faujdar2026]. SIRIN [@belikova2026], RAGognizer [@ridder2026] and EAEV [@jia2026] report RAGTruth results for newer fine-tuned or entity-level detectors, and Kim et al. measure how well a RAG test suite covers its corpus [@kim2026].

## E. The gap

Table I sets out what this work leaves open. In short, the shortcut critique has been made for uncertainty methods, hidden-state probes and GPU detectors, but not for the cheap context-grounded detectors that a CPU-only deployment would use; the generator has been discussed as a nuisance in pooling but not used as a predictor in its own right; per-type evidence on RAGTruth comes from span recall of single trained models [@yamada2026] rather than from a comparison of detectors against baselines; and calibration and CPU cost have not been measured for these detectors on natural RAG answers.

TABLE: Gaps in the literature and where this paper addresses them.
| Question | What is known | What is missing | Here |
|---|---|---|---|
| Do detectors beat shortcuts? | Length rivals uncertainty methods [@janiak2025]; RAGTruth has spurious cues [@dubanowska2025]; length AUROC 0.664 [@rathmayr2026] | Incremental value of CPU detectors beyond length and generator | RQ1, RQ3 |
| Is the generator a confound? | Pooling inflates AUROC [@rathmayr2026] | A generator-only predictor as a baseline | RQ1, RQ3 |
| Which errors are missed? | Call for intrinsic/extrinsic metrics [@ji2022]; low span recall on conflicts [@yamada2026] | Detectors vs. baselines per RAGTruth type | RQ4 |
| Do results transfer across tasks? | Near-ceiling synthetic scores [@chen2026eval; @khan2026]; CPU detectors on HaluEval [@faujdar2026] | CPU detectors on three natural RAG tasks | RQ5 |
| Are scores probabilities? | Calibration of a GPU probe [@rathmayr2026] | Calibration of zero-shot NLI and small encoders by task | RQ6 |
| What does checking cost? | GPU latency [@rathmayr2026; @pai2026] | CPU accuracy and latency, including a small judge | RQ6 |
| Are small judges good enough? | LLM evaluators agree with people [@malin2025] | A 3B judge on natural RAG answers | RQ1 |

# III. The Application

The assistant runs entirely on one computer. Documents are cut into chunks of about 900 characters, embedded with bge-small [@xiao2024] and searched both by vector similarity and by BM25 keywords; the two ranked lists are merged by reciprocal rank fusion and a cross-encoder picks three passages. Llama 3.2 3B [@grattafiori2024], served through Ollama, writes the answer under a prompt that asks for citations and for a plain "I don't know" when the passages do not contain the answer. A LangGraph loop then checks the answer and labels it Safe, Check or Risky. If the answer is risky, the loop can rewrite the question and search again, and after two failed attempts it abstains. The checking methods are these:

- **NLI.** The passages are cut into windows of three sentences. Each claim is compared with the six most similar windows by DeBERTa-v3-base [@he2023] trained on MNLI, FEVER and ANLI. A claim's risk is one minus its highest entailment probability; if one of the three nearest windows contradicts it with probability 0.9 or more and no window entails it, the contradiction probability is used when it is higher. The answer's risk is the highest claim risk.
- **Self-consistency.** Further samples of the same model are compared with the answer by NLI [@manakul2023].
- **Judge.** The same 3B model reads the passages and the numbered claims and gives a yes or no for each claim.
- **Retrieval confidence.** One minus the re-ranker's relevance score for the best passage. It never reads the answer.
- **LettuceDetect (base).** Each claim takes the highest confidence, if at least 0.5, of any unsupported span that overlaps it [@kovacs2025].

The scores are combined by a weighted mean with weights tuned on labelled data. Because a method with weight zero cannot change the result, the application skips such methods, which made checking three to six times faster without changing any score.

# IV. Cutting Answers into Claims

A splitter that cuts at sentence punctuation treats the "2." at the start of a list item as a sentence of its own, and NLI, reasonably, finds nothing in the passages that supports it. We compared four ways of cutting an answer. *Naive* cuts at sentence punctuation only. *Lines* keeps each list item whole, joins a list number to its text and drops the line that introduces the list. *Short* does the same, but reads an item of up to eight words together with the line above the list, so that "Two weeks" becomes a statement about its subject. *Always* adds the line above to every item. The application uses *Short*. The problem is common: 304 of the 875 QA test answers contain two or more list items, and these include 94 of the 160 hallucinated answers. Naive splitting produced 943 pieces without a single letter, spread over 206 answers, and NLI gave 617 of them a risk of 0.5 or more.

# V. Study Design

## A. Data

All data come from RAGTruth [@niu2024]. Its answers were written by GPT-4, GPT-3.5, Llama-2-7B/13B/70B-chat and Mistral-7B-Instruct and annotated at span level. An answer counts as hallucinated if annotators marked at least one span of any type.

*Study 1 (QA).* The test set is every good-quality answer in the QA test split: 875 answers to 150 questions, 160 of them hallucinated. A development set of 300 answers from the training split (98 hallucinated, no question shared with the test set) was used only to look at the four ways of cutting claims. Contexts were capped at 1,500 words, which no test context exceeded.

*Study 2 (Summary and Data2txt).* Good-quality answers from the test split for news summarisation and for data-to-text generation from structured business records with customer reviews, taken in a random order fixed by seed 42. We fixed the sample sizes from a timing run before computing any score: all 900 Summary answers and the first 330 Data2txt answers of the fixed order. The Data2txt context is the structured record written out as text. {{RATES_STUDY2}}

For comparison we also report our earlier mixed test set of 139 answers, which combined a fictional company handbook we wrote (46 answers, 28 with false answers we wrote ourselves), TruthfulQA [@lin2022], HotpotQA [@yang2018] and a small RAGTruth sample, balanced by label.

## B. Detectors and baselines

We evaluate the detectors of Section III with *Short* claims. Self-consistency was left out: the RAGTruth answers come from other models, so samples from our Llama would measure agreement between two models rather than the consistency of the one that wrote the answer. The judge is slow, so it ran on the first 200 QA answers of a random order. The baselines are flagging every answer, the number of words, the number of claims and the *generator prior*, which is the hallucination rate of the model that wrote the answer, estimated on the other folds.

## C. Why pooled AUROC can mislead

Suppose hallucination is more frequent in long answers and in answers from some models, as it is in RAGTruth. Any score that grows with length, or that differs between the styles of different models, will then rank hallucinated answers above correct ones more often than chance, whether or not it reads the passages. A pooled AUROC of 0.7 is therefore compatible with a detector that reads the passages well and with one that mostly measures length. Following the logic of incremental validity, we ask a narrower question: given a model that already knows the length (or the generator), how much does adding the detector score improve the ranking? We also compute AUROC within thirds of the length distribution and within each generator, where these shortcuts are weaker.

## D. Statistics

AUROC is our main measure because it does not depend on a threshold or on the base rate. Several answers share one question or source document, so every 95% interval and two-sided p value comes from a cluster bootstrap that resamples sources (2,000 draws), paired when two methods are compared on the same answers. F1 uses thresholds chosen by five-fold cross-fitting over sources: a threshold is picked on four folds and applied to the fifth. For incremental validity we fit cross-fitted logistic regressions with the baseline alone (the logarithm of the word count, or a one-hot code for the generator) and with the baseline plus the detector score, and compare their out-of-fold AUROC with the paired bootstrap. For error types, answers containing a given type are compared with all correct answers; an answer may contain more than one type. Calibration is measured by the expected calibration error (ECE, ten equal-width bins) and the Brier score, for the raw score and after cross-fitted Platt scaling. We did not correct for multiple comparisons and report intervals throughout.

## E. Protocols

Study 1 followed a protocol written on 1 December 2026, before its results were seen, with the AUROC of NLI with *Short* against *Naive* claims as its primary analysis. Study 2 followed a protocol committed to the project repository on 11 December 2026, before any of its scores existed. It stated three hypotheses: H1, that the 95% interval for the AUROC difference between NLI and the word count would include zero on each task, as in Study 1; H2, that LettuceDetect would beat NLI on each task; and H3, that NLI would be weaker on Data2txt than on Summary.

# VI. Results

## A. RQ1: Detectors against trivial baselines on QA

Table II and Fig. 1 give the QA results. LettuceDetect, trained on the training split of the same corpus, was clearly the best single detector, with an AUROC of 0.824. With its default rule (flag any marked span) it reached an F1 of 0.65, close to the 0.655 published for the base model [@kovacs2025], which suggests that our data handling matches the original. Zero-shot NLI reached 0.715, and its cross-fitted F1 of 0.39 was only a little above the 0.31 obtained by flagging every answer. Retrieval confidence was close to chance. The baselines were uncomfortably close to NLI: the word count reached 0.702 (difference +0.012, 95% CI -0.037 to 0.062, p = 0.63) and the generator prior 0.685 (0.647 to 0.723). An exploratory weighted mix of NLI, LettuceDetect and retrieval, with weights chosen on four folds and tested on the fifth, gave LettuceDetect 0.9 of the weight in every fold and reached 0.854 (+0.030 over LettuceDetect, 0.006 to 0.053, p = 0.01); without LettuceDetect, all of the weight went to NLI.

The small judge did not help. On the 200 judged answers (42 hallucinated) its AUROC was 0.565 (0.496 to 0.632), an interval that includes chance, while NLI reached 0.748, the word count 0.727 and LettuceDetect 0.871 on the same answers. In 20 of its 200 replies the judge returned a different number of verdicts than there were claims.

TABLE: QA test answers (875, 160 hallucinated). F1 with cross-fitted thresholds. * = trained on RAGTruth.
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

![AUROC on the 875 QA test answers. Grey bars are baselines that never compare the answer with the passages. * = trained on RAGTruth.](fig_qa_auroc.png)

## B. RQ2: List-aware claims

The primary result of Study 1 is negative. *Short* claims changed the AUROC of NLI by +0.011 (95% CI -0.010 to 0.034, p = 0.33), and by +0.008 (p = 0.48) without the 40 answers that had been part of our first evaluation. Within list answers the gain was +0.032 when claim risks were combined by their maximum (p = 0.14) and +0.070 when they were averaged (0.024 to 0.117, p = 0.005), but on the 128 development lists the averaged gain was only +0.014 (p = 0.66), so we treat the list effect as a hypothesis for new data rather than a finding. The repair still matters to users of the application: it removes claims that have no meaning, and correct list answers changed from Risky to Safe in two of the three cases we tried.

## C. RQ3: What detectors add beyond length and generator

Length and generator are strong baselines because hallucination in RAGTruth QA is concentrated in long answers from particular models (Table III). The three Llama-2 models wrote the longest answers, 121 to 162 words on average, and 123 of the 160 hallucinated ones; GPT-4 hallucinated once in 150 answers. A detector that gives long answers from these models a high risk will look competent without reading anything.

NLI does read something, though not much. Within thirds of the length distribution its AUROC stayed between 0.645 and 0.673. In the cross-fitted regressions of Table IV, adding the NLI score to the log word count raised the AUROC from 0.697 to 0.728 (+0.031, 95% CI 0.012 to 0.050, p = 0.002), and adding it to the generator raised it from 0.685 to 0.748 (+0.063, 0.040 to 0.086). LettuceDetect added several times as much: +0.147 over length and +0.188 over the generator. Within the four generators that produced at least ten hallucinated answers, NLI ranged from 0.590 (Llama-2-7B) to 0.788 (Mistral-7B), while LettuceDetect stayed between 0.755 and 0.845. NLI is therefore less stable across generators as well as weaker.

TABLE: QA answers by generator. AUROC with 95% CI, not computed below ten hallucinated answers.
| Generator | n | Hal. | Mean words | NLI | Lettuce Detect | Words |
|---|---|---|---|---|---|---|
| GPT-4 | 150 | 1 | 96.9 | - | - | - |
| GPT-3.5 | 141 | 5 | 71.0 | - | - | - |
| Mistral-7B | 136 | 31 | 97.0 | 0.788 (0.681-0.885) | 0.845 (0.757-0.925) | 0.731 (0.620-0.835) |
| Llama-2-7B | 149 | 52 | 161.6 | 0.590 (0.489-0.688) | 0.755 (0.668-0.832) | 0.570 (0.469-0.671) |
| Llama-2-13B | 150 | 36 | 133.0 | 0.627 (0.524-0.730) | 0.840 (0.757-0.917) | 0.671 (0.566-0.769) |
| Llama-2-70B | 149 | 35 | 120.9 | 0.629 (0.526-0.727) | 0.820 (0.729-0.901) | 0.549 (0.435-0.666) |

TABLE: Incremental validity on QA: out-of-fold AUROC of cross-fitted logistic regressions.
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

Table V and Fig. 2 break the QA results down by error type. Unsupported additions were the easier case. Against all correct answers, NLI reached 0.746 on the 109 answers with evident baseless information and 0.715 on the 40 with subtle baseless information; LettuceDetect reached 0.882 and 0.861. Contradictions were the hard case for every method. On the 26 answers with an evident conflict, NLI reached only 0.569 (0.471 to 0.671), LettuceDetect 0.624 and the word count 0.578. At the cross-fitted threshold, LettuceDetect flagged 73% of the answers with baseless information but only 27% of those with a conflict. The QA test split contains no subtle conflict.

We did not expect this. NLI models are trained on contradiction as one of their three classes, so we had assumed that conflicts would be their strongest case. To see what conflicts look like, we examined the marked spans (exploratory). The 30 conflict spans in these answers were shorter than the baseless ones (median 13 words against 18 for evident and 15 for subtle baseless information) and named fewer entities with capital letters (40% against 58% and 49%). Numbers were not the difference: about half of both evident types contained a digit (50% and 47%). A typical conflict is a short change inside a sentence that otherwise matches the passage.

TABLE: AUROC by RAGTruth error type on QA (answers with the type against all 715 correct answers) and share of those answers flagged at the cross-fitted threshold.
| Error type | n | NLI | Lettuce Detect | Words | Flagged, NLI | Flagged, Lettuce |
|---|---|---|---|---|---|---|
| Evident conflict | 26 | 0.569 | 0.624 | 0.578 | 42% | 27% |
| Evident baseless info | 109 | 0.746 | 0.882 | 0.749 | 58% | 73% |
| Subtle baseless info | 40 | 0.715 | 0.861 | 0.696 | 58% | 73% |
| Subtle conflict | 0 | - | - | - | - | - |

![AUROC by error type on QA, against all correct answers. Contradictions of the passages are the hardest case for every detector.](fig_types.png)

## E. RQ5: Summarisation and data-to-text (Study 2)

{{STUDY2_TEXT}}

{{STUDY2_TABLE}}

![AUROC with 95% intervals by task. Summary and Data2txt were scored under a protocol fixed before the runs.](fig_tasks.png)

## F. RQ6: Calibration and cost

Raw NLI risks should not be read as probabilities. On QA their mean was 0.685, while only 18.3% of the answers were hallucinated, which gives an expected calibration error of 0.504 and a Brier score of 0.479 (Fig. 4). Cross-fitted Platt scaling, a single logistic rescaling that does not change the ranking, reduced these to 0.009 and 0.142. LettuceDetect was much better calibrated out of the box (ECE 0.120, Brier 0.118; after scaling 0.023 and 0.096). {{CALIB_STUDY2}}

On our CPU, with other programs running, the median time per QA answer was 0.7 s for LettuceDetect and 8.6 s for the judge. {{COST_STUDY2}}

![Reliability of NLI and LettuceDetect scores on QA, raw and after cross-fitted Platt scaling. The dotted line marks perfect calibration.](fig_calibration.png)

## G. Easy test sets and natural ones

Our earlier mixed test set had suggested a strong detector. On its 64-answer test half, NLI had an F1 of 0.86 and an AUROC of 0.93, and on the handbook questions alone its AUROC was 0.99. Table VII shows how the same method fares as the errors become less artificial: near-perfect on false answers we wrote ourselves, 0.81 on a balanced RAGTruth sample, and 0.715 on all RAGTruth QA answers.

TABLE: AUROC of NLI and LettuceDetect by test set.
| Test set | Answers | Hal. | NLI | LettuceDetect |
|---|---|---|---|---|
| Own handbook (errors written by us) | 46 | 28 | 0.99 | 0.88 |
| TruthfulQA | 30 | 15 | 0.94 | 0.71 |
| RAGTruth sample (balanced) | 40 | 20 | 0.81 | 0.93 |
| HotpotQA | 23 | 5 | 0.48 | 0.47 |
| RAGTruth QA, all test | 875 | 160 | 0.715 | 0.824 |
{{EASY_TABLE_ROWS}}

# VII. Discussion

## A. What the scores measure

The QA results support a modest reading of zero-shot NLI. Its score does contain information about the passages, since it adds a reliable amount to length and to generator identity, but most of its pooled AUROC could be obtained without reading anything. This mirrors what Janiak et al. found for uncertainty methods [@janiak2025] and what Rathmayr et al. bounded for their probe [@rathmayr2026], and it extends the point to the cheap detectors that a CPU-only system would actually use. The comparison with LettuceDetect is the useful one: a small encoder trained on RAG answers adds almost five times as much beyond length as zero-shot NLI does. Training on in-domain errors matters more than the choice of a general entailment model.

{{DISCUSSION_TASKS}}

## B. Why contradictions are hard

The weakness on conflicts is consistent with Yamada and Arase, whose span detector recalled 15.8% of evident conflicts against 75.8% of evident baseless information; they suggest that a conflicting answer sits close to highly relevant input text, which makes it look supported [@yamada2026]. Our span statistics fit this account. A conflict is usually a short change inside a sentence that otherwise follows the passage, so the nearest window is relevant and largely agrees with the claim. An NLI model that sees mostly overlapping content tends to predict entailment or neutral rather than contradiction, and taking the highest entailment over six windows makes this worse, because one paraphrase is enough to make the claim look safe. Answer length helps little either: the word count separated conflicts from correct answers with an AUROC of only 0.578. Ji et al. had already noted that verification models are fragile with numbers, negation and comparisons [@ji2022]; our data suggest that the deeper problem is locality rather than numbers, since numbers were equally common in both error types. Checks that compare entities and quantities one by one [@jia2026; @zeba2026], or that tolerate paraphrase without hiding substitutions [@yang2026], are the natural next step.

The practical consequence is uncomfortable. Contradictions are arguably the more harmful error, since an answer that states the wrong number or date while citing the right document looks trustworthy. A single pooled score hides exactly this weakness, which is why the fine-grained evaluation that Ji et al. called for [@ji2022] and the taxonomy of Khan et al. [@khan2026] matter for evaluation as much as for prompting.

## C. Small judges are not large judges

The finding that LLM evaluators agree best with people [@malin2025] rests mainly on large models. Our 3B judge was near chance and often lost track of the claims it was asked to judge, in line with the low untrained F1 that Goel et al. report for a model of this size [@goel2026]. Under a CPU budget, the most accurate checker we tested was also one of the cheapest.

## D. Recommendations

For evaluations of hallucination detectors on natural RAG answers, we suggest five reporting habits. Report the word count and, when answers come from several models, the generator prior next to every detector. Report what the detector adds to these baselines, not only its pooled AUROC. Break the results down by error type, at least separating contradictions from unsupported additions. Report calibration if scores are meant to be shown to users. Report the hardware and the time per answer.

For a local RAG application without a GPU, our results point to a small trained encoder such as LettuceDetect as the main checker, with NLI kept as a second, sentence-level explanation rather than as the decision rule. Thresholds should be set on calibrated scores, fitted on a few hundred labelled answers from the target domain; a raw NLI risk of 0.5 would mark most correct answers as risky. Methods that receive zero weight should not be run at all, and users should be shown which sentence is unsupported rather than a single label.

# VIII. Threats to Validity

*Construct validity.* Labels are RAGTruth's human span annotations, and an answer counts as positive if any span is marked. Long answers have more chances to contain a marked span, which is part of why length is a strong baseline; this is a property of response-level labels in general, not of our setup.

*Internal validity.* We had some earlier contact with test data. Forty Study 1 test answers had been part of our first evaluation, and we noticed the list problem partly by reading four test answers; the primary analysis is repeated without the 40. The analyses for RQ3, RQ4 and RQ6 on QA were designed after the Study 1 results were known and are exploratory, and the span statistics in Section VI-D are descriptive. No correction for multiple comparisons was applied.

*External validity.* All three tasks come from one English corpus whose answers were written by six models from 2023. LettuceDetect was trained on the training split of the same corpus, so its results are in-domain and probably optimistic. We used one NLI model and one 3B judge, and the window sizes, thresholds and the eight-word rule were fixed in the application rather than searched. Study 2 used 330 of the Data2txt answers to keep the run within a day. The labels of our own mixed test set and of HotpotQA come from string matching, not from people.

*Literature.* We checked every reference against Crossref, arXiv or the publisher's page. For five of the thirty journal articles we could not access the abstract, and we cite those only for what their titles state.

# IX. Conclusion

Cheap hallucination detectors for RAG have to be compared with cheap baselines, and zero-shot NLI only just passes that test: on human-labelled QA answers, the word count and the identity of the model that wrote the answer each come within a few points of it, although NLI adds a small and reliable amount beyond both. A small encoder trained on RAG answers was clearly better, faster and better calibrated. Every detector we tested was weakest on answers that contradict their passages, which appear to be short changes inside otherwise faithful sentences. {{CONCLUSION_STUDY2}} None of this was visible on the balanced test set we had built ourselves. Future work should test these detectors outside RAGTruth and on current generators, add entity- and number-level comparisons aimed at contradictions, collect a second human annotation of our own test set, and test the list effect on new data.

# Reproducibility

The application, both protocols, all scores and the scripts that produce every number in this paper are in the public repository github.com/muhammad-humayun/Hallucination-Detection-RAG (see docs/paper, eval/paper_nli.py, eval/paper_report.py, eval/paper_v2.py, eval/paper_v2_report.py and eval/results/paper). The random seed is 42.

# Use of AI Assistance

An AI assistant (Claude, Anthropic) helped to write the code, run the experiments, check the references and draft this text. The authors are responsible for checking the code, the numbers and the references, and must adapt this statement to the rules of their university and venue before submission.
