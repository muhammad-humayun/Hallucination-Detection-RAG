# Lesson 7: LLM-as-judge, LettuceDetect and retrieval confidence

## Method 3: LLM-as-judge

**Idea:** use a second LLM call as a fact-checker. Writing an answer and
checking an answer are different tasks; a model is often better at the second.

The judge prompt gives Llama the passages and the answer's sentences as a
numbered list and asks, for each one: "is every fact in it stated in the
context?" It must reply in JSON:

```json
{"verdicts": ["yes", "no"]}
```

Risk is 0 for "yes", 1 for "no". We ask Ollama for JSON output so the reply can
be read by code; if it still cannot be read, the risk is 0.5 (unknown).

- **Strength:** understands paraphrase and reasoning that NLI misses.
- **Limit:** the judge is itself an LLM and can be wrong or too lenient; a small
  3B model is a weak judge. A judge from the same model family may also share
  the generator's blind spots.

Code: `app/detectors/judge.py`.

## Extra method: LettuceDetect

A small encoder model (ModernBERT, 150M parameters) that was **fine-tuned on
RAGTruth** for exactly this job. It reads passages + question + answer together
and marks the words it thinks are unsupported, each with a confidence.

It is not in the proposal's list. We added it as a trained baseline: the other
methods are "zero-shot" (no training on hallucination data), this one is
supervised. Comparing the two kinds is a useful result.

Because it was trained on RAGTruth's training split, we evaluate on the **test**
split only, otherwise the comparison would be unfair.

Code: `app/detectors/lettuce.py`.

## Method 4: retrieval confidence

**Idea:** if the search found nothing relevant, the model had nothing to read
and probably guessed. This method never looks at the answer.

`risk = 1 - (re-ranker relevance of the best passage)`

- **Strength:** nearly free, and catches "the document does not cover this".
- **Limit:** a relevant passage does not guarantee a faithful answer, so on its
  own it is a weak detector. It is useful as one input to the combined score.

Code: `app/detectors/retrieval.py`.

## The common interface

All five methods take the same input (`CheckInput`) and return the same output
(`MethodResult`: one risk per sentence, 0 to 1). That is what makes them
comparable and mixable. See `app/detectors/common.py` and `__init__.py`.

## Viva questions

**Q: Why ask the judge for JSON?**
Free text is hard to parse reliably. A fixed JSON form lets the program read one
verdict per sentence.

**Q: What is the difference between zero-shot and supervised detectors here?**
NLI, self-consistency, the judge and retrieval confidence were never trained on
hallucination labels. LettuceDetect was trained on RAGTruth. Supervised usually
wins on data like its training set and may drop on different data.

**Q: Why is retrieval confidence only a weak signal?**
It measures the search, not the answer. The model can still distort a perfectly
relevant passage.
