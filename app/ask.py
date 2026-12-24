"""Ask a question from the command line.

Usage:  python -m app.ask "your question"            LettuceDetect + NLI, and the LLM judge shown (not counted)
        python -m app.ask "your question" --quick    LettuceDetect + NLI only (the scoring rule)
        python -m app.ask "your question" --plain    plain RAG, no verification
        python -m app.ask                            interactive loop
"""

import sys
import time
from dataclasses import asdict

from app import logs
from app.config import settings
from app.detectors import TITLES
from app.generate import standalone_question, stream_answer
from app.router import GREETING_REPLY, find_passages, question_type


# region Pipeline
def stream_question(question: str, check: bool = True, deep: bool = False,
                    history: list[tuple[str, str]] | None = None, log: bool = True):
    """Answer a question and report progress while working. Yields
    ("node", step_name), ("token", text) and finally ("final", result).

    check=True: self-checking agent (verify, retry, abstain). check=False: plain RAG.
    history: earlier (question, answer) pairs, so follow-up questions are understood."""
    if question_type(question) == "greeting":
        result = {"question": question, "standalone": question, "answer": GREETING_REPLY, "passages": [],
                  "verification": None, "seconds": {"retrieve": 0, "generate": 0, "verify": 0}, "mode": "chat"}
        yield "final", result
        return

    if check:
        from app.agent import stream_agent

        result = None
        for kind, value in stream_agent(question, deep=deep, history=history):
            if kind == "final":
                result = value
            else:
                yield kind, value
        mode = "deep" if deep else "self-checking"
    else:
        t0 = time.perf_counter()
        # region Summary requests are never rewritten (same rule as the agent)
        if question_type(question) == "overview":
            standalone = question
        else:
            standalone = standalone_question(question, history)
        # endregion
        passages = find_passages(standalone)
        yield "node", "retrieve"
        t1 = time.perf_counter()
        answer = ""
        for piece in stream_answer(standalone, passages):
            answer += piece
            yield "token", piece
        t2 = time.perf_counter()
        result = {
            "question": question, "standalone": standalone, "answer": answer.strip(),
            "passages": passages, "verification": None,
            "seconds": {"retrieve": round(t1 - t0, 2), "generate": round(t2 - t1, 2), "verify": 0},
        }
        mode = "plain"
    result["mode"] = mode
    if log:
        try:
            logs.log_interaction(result, mode)
        except Exception as exc:  # logging must never break an answer
            print(f"[logs] could not save: {exc}")
    yield "final", result


def answer_question(question: str, check: bool = True, deep: bool = False, log: bool = True,
                    history: list[tuple[str, str]] | None = None) -> dict:
    """Same as stream_question, but just returns the finished result."""
    for kind, value in stream_question(question, check, deep, history, log):
        if kind == "final":
            return value


# region Error messages
DATABASE_WORDS = ("hnsw", "segment", "chroma", "collection", "sqlite")
MODEL_WORDS = ("connect", "ollama", "refused", "model", "pull", "timed out", "timeout")


def error_hint(exc: Exception) -> str:
    """A hint that matches the real problem, not always "is Ollama running?"."""
    message = str(exc).lower()
    if any(word in message for word in DATABASE_WORDS):
        return ("The document store could not be read. Restart the app; if it happens again, "
                "click 'Remove all documents' and add them again.")
    if settings.provider == "groq":
        return "Check the Groq key in .env and your internet connection."
    if any(word in message for word in MODEL_WORDS) or isinstance(exc, (ConnectionError, TimeoutError)):
        return f"Is Ollama running with '{settings.llm_model}' pulled?"
    return "Try again. If it keeps happening, restart the app."
# endregion


def result_to_dict(result: dict) -> dict:
    """Plain-JSON version of a result, for the API."""
    v = result.get("verification")
    return {
        "question": result["question"],
        "answer": result["answer"],
        "mode": result.get("mode"),
        "label": v.label if v else None,
        "risk": v.risk if v else None,
        "verification": asdict(v) if v else None,
        "passages": [asdict(p) for p in result["passages"]],
        "seconds": result["seconds"],
        "retries": result.get("retries", 0),
        "gave_up": result.get("gave_up", False),
        "steps": result.get("steps", []),
    }
# endregion


# region Printing
MARKS = {"Safe": "ok", "Check": "??", "Risky": "!!"}


def print_check(v) -> None:
    """Print the score, the methods and every sentence."""
    print(f"\nLABEL: {v.label.upper()}   hallucination score: {v.risk:.2f}")
    if v.thresholds:
        print(f"  (Check from {v.thresholds['check']:.2f}, Risky from {v.thresholds['risky']:.2f})")
    for name, risk in v.method_risks.items():
        weight = v.weights.get(name, 0)
        seconds = v.method_seconds.get(name, 0)
        print(f"  {TITLES[name]:<22} risk {risk:.2f}   weight {weight:.2f}   {seconds:.1f}s")
    for sentence in v.sentences:
        print(f"  [{MARKS[sentence.level]}] {sentence.risk:.2f}  {sentence.text}")


def print_attempts(result: dict) -> None:
    """Print the retries, if there were any."""
    steps = result.get("steps", [])
    gave_up = result.get("gave_up", False)
    if len(steps) <= 1 and not gave_up:
        return
    ending = "gave up" if gave_up else "corrected"
    print(f"\nATTEMPTS ({result['retries']} retries, {ending})")
    for step in steps:
        print(f"  {step['attempt']}. {step['label']} {step['risk']:.2f}  query: {step['query']}")
        print(f"     answer: {step['answer']}")


def print_result(result: dict) -> None:
    print("\nANSWER\n  " + result["answer"])
    if result["verification"] is not None:
        print_check(result["verification"])
    print_attempts(result)

    print("\nSOURCES")
    for number, p in enumerate(result["passages"], start=1):
        print(f"  [{number}] {p.source} p.{p.page}  relevance={p.relevance:.2f} "
              f"({p.found_by})  {p.text[:70]}...")
    s = result["seconds"]
    print(f"\nTIME  retrieve {s['retrieve']}s | generate {s['generate']}s | verify {s['verify']}s\n")


def main(argv: list[str]) -> None:
    check = "--plain" not in argv
    deep = "--quick" not in argv
    words = []
    for argument in argv:
        if not argument.startswith("--"):
            words.append(argument)

    # A question was given: answer it and stop.
    if words:
        print_result(answer_question(" ".join(words), check, deep))
        return

    # No question: keep asking, and remember the conversation.
    print("Ask a question (empty line to quit). Follow-up questions remember the conversation.")
    history = []
    while True:
        question = input("> ").strip()
        if not question:
            break
        result = answer_question(question, check, deep, history=history)
        print_result(result)
        history.append((result.get("standalone", question), result["answer"]))


if __name__ == "__main__":
    main(sys.argv[1:])
# endregion
