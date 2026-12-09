"""Self-correction loop built with LangGraph.

    retrieve -> generate -> verify -> decide
                                        |- Safe / Check / Abstained ... done
                                        |- Risky, retries left ........ rewrite query -> retrieve again
                                        |- Risky, no retries left ..... abstain ("I don't know")

A retry does two things: it searches again with a rewritten query, and it tells
the model which of its sentences were rejected so it does not repeat them.

LangGraph words: the STATE is a dictionary passed from step to step; a NODE is
a function that reads the state and returns the keys it changed; an EDGE says
which node runs next, and a CONDITIONAL EDGE picks the next node with a function.
"""

import time
from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app import generate as gen
from app import router
from app import verify as ver
from app.config import settings
from app.text import strip_citations

FINAL_ABSTAIN = "I don't know based on the documents."


# region State
class State(TypedDict, total=False):
    question: str         # what the user typed
    history: list         # earlier (question, answer) pairs, for follow-up questions
    standalone: str       # the question made understandable on its own
    query: str            # current search query (rewritten on retries)
    deep: bool            # also run the slow methods (self-consistency, judge)
    passages: list
    answer: str
    verification: ver.Verification
    retries: int
    rejected: list[str]   # sentences that failed verification so far
    steps: list[dict]     # one entry per attempt, for the UI and logs
    seconds: dict
    gave_up: bool


def _timed(state: State, stage: str, started: float) -> dict:
    """Add the time since `started` to the total of this stage."""
    seconds = dict(state.get("seconds", {}))
    time_used = time.perf_counter() - started
    seconds[stage] = round(seconds.get(stage, 0) + time_used, 2)
    return seconds
# endregion


# region Nodes
def condense_node(state: State) -> dict:
    """Chat memory: resolve "it", "that", "and for X?" using the conversation so far."""
    t = time.perf_counter()
    # region Summary requests are never rewritten
    # "Summarize this document" contains "this", which looks like a follow-up.
    # Rewriting it turned it into a question about the last topic.
    if router.question_type(state["question"]) == "overview":
        question = state["question"]
        return {"standalone": question, "query": question, "seconds": _timed(state, "generate", t)}
    # endregion
    standalone = gen.standalone_question(state["question"], state.get("history"))
    return {"standalone": standalone, "query": standalone, "seconds": _timed(state, "generate", t)}


def retrieve_node(state: State) -> dict:
    t = time.perf_counter()
    passages = router.find_passages(state["query"])
    return {"passages": passages, "seconds": _timed(state, "retrieve", t)}


def generate_node(state: State) -> dict:
    t = time.perf_counter()
    answer = gen.generate(state["standalone"], state["passages"], rejected=state.get("rejected"))
    return {"answer": answer, "seconds": _timed(state, "generate", t)}


def verify_node(state: State) -> dict:
    t = time.perf_counter()
    methods = settings.method_list(deep=state.get("deep", False))
    if gen.is_overview(state["passages"]):
        # Summaries differ every time, and their passages were not found by search.
        methods = [m for m in methods if m not in ("consistency", "retrieval")]
    v = ver.verify(state["standalone"], state["answer"], state["passages"], methods)

    flagged = []
    for sentence in v.sentences:
        if sentence.level == "Risky":
            flagged.append(sentence.text)

    step = {
        "attempt": state.get("retries", 0) + 1,
        "query": state["query"],
        "answer": state["answer"],
        "label": v.label,
        "risk": v.risk,
        "flagged": flagged,
    }
    all_steps = state.get("steps", []) + [step]
    return {"verification": v, "steps": all_steps, "seconds": _timed(state, "verify", t)}


def decide(state: State) -> str:
    """Choose what happens after the check."""
    if state["verification"].label != "Risky":
        return "done"
    # Without auto-correct a Risky answer is shown with its label, as in the proposal.
    if not settings.auto_correct:
        return "done"
    if state.get("retries", 0) < settings.max_retries:
        return "retry"
    return "abstain"


def rewrite_node(state: State) -> dict:
    """Prepare the next try: a new search query and the sentences to avoid."""
    t = time.perf_counter()
    last_step = state["steps"][-1]
    rejected = list(state.get("rejected", []))
    for sentence in last_step["flagged"]:
        rejected.append(strip_citations(sentence))
    return {
        "query": gen.rewrite_query(state["standalone"]),
        "retries": state.get("retries", 0) + 1,
        "rejected": rejected,
        "seconds": _timed(state, "generate", t),
    }


def abstain_node(state: State) -> dict:
    """Give up: a safe "I don't know" is better than an unsupported answer."""
    return {"answer": FINAL_ABSTAIN, "gave_up": True,
            "verification": ver.Verification(label="Abstained", risk=0.0)}
# endregion


# region Graph
@lru_cache(maxsize=1)
def build_graph():
    graph = StateGraph(State)
    graph.add_node("condense", condense_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_node("verify", verify_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("abstain", abstain_node)
    graph.add_edge(START, "condense")
    graph.add_edge("condense", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", decide, {"done": END, "retry": "rewrite", "abstain": "abstain"})
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("abstain", END)
    return graph.compile()


def _inputs(question: str, deep: bool, history: list | None) -> dict:
    return {"question": question, "history": history or [], "retries": 0, "deep": deep}


def run_agent(question: str, deep: bool = False, history: list | None = None) -> dict:
    """Run the whole loop and return the finished result."""
    final_state = build_graph().invoke(_inputs(question, deep, history))
    return _result(question, final_state)


def stream_agent(question: str, deep: bool = False, history: list | None = None):
    """Run the loop and report progress while it works. Yields:
        ("node", name)    a step finished (condense, retrieve, generate, verify, rewrite, abstain)
        ("token", text)   a piece of the answer, as the model writes it
        ("final", result) the finished result, same shape as run_agent()
    """
    final = None
    stream = build_graph().stream(_inputs(question, deep, history),
                                  stream_mode=["messages", "updates", "values"])
    for mode, payload in stream:
        if mode == "messages":
            chunk, meta = payload
            # Only the answer is shown; the judge and the extra samples also call the LLM.
            if meta.get("langgraph_node") == "generate" and chunk.content:
                yield "token", chunk.content
        elif mode == "updates":
            for node in payload:
                yield "node", node
        else:
            final = payload
    yield "final", _result(question, final)


def _result(question: str, final: dict) -> dict:
    """Turn the final state into the result the app shows."""
    seconds = {"retrieve": 0, "generate": 0, "verify": 0}
    seconds.update(final.get("seconds", {}))
    return {
        "question": question,
        "standalone": final.get("standalone", question),
        "answer": final["answer"],
        "passages": final["passages"],
        "verification": final["verification"],
        "seconds": seconds,
        "steps": final["steps"],
        "retries": final.get("retries", 0),
        "gave_up": final.get("gave_up", False),
    }
# endregion
