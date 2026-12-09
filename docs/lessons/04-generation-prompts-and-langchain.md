# Lesson 4: Generating the answer (prompts, Ollama, LangChain)

## The idea

After retrieval we build a **prompt**: instructions + the passages + the
question, and send it to Llama. The prompt is the only control we have over the
model, so its wording matters.

## Our prompt

```
System: You answer questions using ONLY the numbered passages you are given.
        - Cite the passage like [1] or [2].
        - Do not use outside knowledge and do not guess.
        - If the passages do not contain the answer, reply exactly: I don't know
User:   Passages:
        [1] Every full-time employee receives 24 days of paid annual leave...
        [2] ...
        Question: How many days of annual leave do employees get?
        Answer:
```

Three choices in it:

- **"ONLY the passages"** pushes the model away from its own memory (grounding).
- **Citations** let the user check, and let us see which passage a claim came from.
- **An exact abstain phrase** ("I don't know") gives the model a safe exit and
  gives our code something it can detect reliably.

## Temperature

Temperature controls randomness. At 0 the model always picks the most likely
word, so the same question gives the same answer; we use that for the real
answer. At 1.0 it samples more freely; we use that on purpose in the
self-consistency check (lesson 6).

## Ollama and LangChain

**Ollama** runs the Llama model on your own computer and exposes it locally, so
no API key and no data leaves the machine.

**LangChain** is a library for building LLM applications. Its central idea is a
**chain**: steps joined with the `|` operator.

```python
chain = ANSWER_PROMPT | llm() | StrOutputParser()
answer = chain.invoke({"passages": ..., "question": ...})
```

- `ChatPromptTemplate` fills the placeholders in the prompt.
- `ChatOllama` sends it to the local model.
- `StrOutputParser` returns the reply as plain text.

## Where it is in the code

`app/generate.py`: the prompts, `llm()`, `generate_from_texts`,
`rewrite_query` (used on retries) and `is_abstention`.

## Viva questions

**Q: What is grounding?**
Making the model base its answer on supplied text rather than on its memory. We
do it with the prompt, and we verify it afterwards with the detectors.

**Q: Why temperature 0 for the answer?**
So the answer is repeatable and the model takes the most likely, least creative
continuation, which lowers the chance of invented details.

**Q: Why run the model locally with Ollama?**
It is free, needs no API key and keeps documents private. The cost is speed: on
a CPU a 3B model needs several seconds per answer.
