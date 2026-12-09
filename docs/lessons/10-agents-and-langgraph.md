# Lesson 10: The self-correction agent (LangGraph)

## From pipeline to agent

A **pipeline** runs fixed steps in a fixed order: retrieve, generate, done.
An **agent** looks at its own result and **decides what to do next**. Ours
decides: is this answer good enough, should I try again, or should I give up?

```
retrieve -> generate -> verify -> decide
                                    |- Safe / Check ............ show the answer
                                    |- Risky, retries left ..... rewrite the query -> retrieve again
                                    |- Risky, no retries left .. "I don't know based on the documents."
```

The retry loop is an extra: it runs only when Auto-correct is on. Off (default), a
Risky answer is shown with its label, as in the proposal.

## What a retry changes

Trying the same thing again would give the same answer (temperature 0). So a
retry changes two inputs:

1. **A rewritten search query.** Llama turns the question into a shorter,
   keyword-style query. Different query, possibly better passages.
2. **Feedback.** The sentences that failed the check are put into the prompt:
   "these statements are NOT supported; do not repeat them".

## Abstaining

After 2 failed retries the agent answers "I don't know based on the documents."
For a system people rely on, a wrong confident answer is worse than no answer.
The hard limit also guarantees the loop always ends.

## LangGraph in four words

| Word | Meaning | In our code |
|---|---|---|
| State | A dictionary passed from step to step | question, query, passages, answer, verification, retries, steps |
| Node | A function that reads the state and returns what it changed | `retrieve_node`, `generate_node`, `verify_node`, `rewrite_node`, `abstain_node` |
| Edge | "After A, run B" | retrieve -> generate -> verify |
| Conditional edge | A function picks the next node | `decide` returns "done", "retry" or "abstain" |

```python
graph.add_conditional_edges("verify", decide,
                            {"done": END, "retry": "rewrite", "abstain": "abstain"})
graph.add_edge("rewrite", "retrieve")      # this edge makes the loop
```

## Testing an agent

The decisions are tested without any model: `tests/test_agent.py` replaces
retrieve, generate and verify with fakes and checks the logic, for example that
three Risky verdicts in a row lead to exactly 3 attempts and then an abstention.

## Logging

Every question is saved to `data/logs.db` (SQLite) with its label, score,
retries and timings (`app/logs.py`). The History tab reads it, and it gives real
usage numbers for the report.

## Where it is in the code

`app/agent.py` (the graph), `app/ask.py` (entry point), `app/api.py` (REST API),
`ui/streamlit_app.py` (web page).

## Viva questions

**Q: What makes this an agent and not a pipeline?**
It evaluates its own output and chooses the next action (accept, retry with a
new query, or abstain) instead of following one fixed path.

**Q: How do you make sure the loop cannot run forever?**
A retry counter in the state and a hard limit of 2; after that the conditional
edge can only go to "abstain".

**Q: Why abstain instead of showing the best attempt?**
An unsupported answer that looks confident can mislead. Saying "I don't know" is
the safe failure, and the user can still see the rejected attempts.
