# Lesson 1: LLMs and why they hallucinate

## The idea

A large language model (LLM) such as Llama does one thing: given some text, it
predicts the next word. It was trained on a huge amount of text, so its
predictions are fluent. But it does not look anything up. It has no database of
facts, only patterns.

So when you ask "Who is the CEO of Northwind Robotics?", the model does not
think "I have no record of this". It produces the most likely-sounding
continuation, for example "The CEO is John Smith." That is a **hallucination**:
text that sounds right but is not supported by any source.

## Two kinds

| Kind | Meaning | Example |
|---|---|---|
| Intrinsic | The answer contradicts the source | Source says 5 days, answer says 12 days |
| Extrinsic | The answer adds something the source never said | "They also get a yearly bonus" |

Our detectors must catch both. NLI is good at the first kind (contradiction);
LettuceDetect, self-consistency and the judge are better at the second.

## Why RAG helps but does not solve it

RAG gives the model real passages to read before it answers. Three things can
still go wrong:

1. **Bad retrieval:** the search returns the wrong passages, so the model guesses.
2. **Ignored context:** the right passage is there, but the model uses its memory instead.
3. **Mixing:** the model blends passage facts with its own invented details.

RAGTruth, a dataset of real RAG answers labelled by people, found hallucinated
text in 43% of answers. That is the reason this project exists.

## Where it is in the code

- `app/generate.py`: `STRICT_SYSTEM` is the prompt that tells Llama to use only
  the passages and to say "I don't know" otherwise. `LOOSE_SYSTEM` is a prompt
  without that rule; the evaluation uses it to see what the model does when
  nothing stops it from guessing.

## Viva questions

**Q: What is a hallucination?**
A fluent answer that is not supported by the source documents (or by facts). The
model is not lying; it is predicting likely words without checking them.

**Q: Why does an LLM hallucinate instead of saying "I don't know"?**
Because it is trained to continue text, and in its training data a question is
almost always followed by an answer, not by "I don't know".

**Q: If RAG gives the model the documents, why is a detector still needed?**
Because retrieval can fail and the model can ignore or distort the passages.
The user cannot see that, so the system has to check and warn.
