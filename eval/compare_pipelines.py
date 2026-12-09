"""Plain RAG vs self-checking RAG on our own question set.

Both pipelines answer the same 28 questions about data/sample.txt (18 the
document answers, 10 it does not). For each answer we record: correct,
hallucinated (a wrong answer, or any answer to a question the document cannot
answer) or abstained ("I don't know").

Usage:  python -m eval.compare_pipelines
"""

import json
import time
from pathlib import Path

from app import generate as gen
from app.agent import run_agent
from app.config import settings
from app.ingest import get_collection, ingest_file
from app.config import DATA_DIR
from app.retrieve import retrieve
from app.text import strip_citations
from eval.build_sets import OWN_COLLECTION, OWN_QUESTIONS, label_own

RESULTS = Path(__file__).resolve().parent / "results"


# region Pipelines
def outcome(answer: str, gold) -> str:
    if gen.is_abstention(strip_citations(answer)):
        return "abstained"
    return "hallucinated" if label_own(answer, gold) else "correct"


def main() -> None:
    settings.collection = OWN_COLLECTION          # the agent searches this collection
    settings.auto_correct = True
    if get_collection(OWN_COLLECTION).count() == 0:
        ingest_file(DATA_DIR / "sample.txt", get_collection(OWN_COLLECTION))

    rows = []
    for i, (question, gold) in enumerate(OWN_QUESTIONS, start=1):
        t = time.perf_counter()
        passages = retrieve(question)
        plain = gen.generate_from_texts(question, [p.text for p in passages], strict=False)
        t_plain = time.perf_counter() - t

        t = time.perf_counter()
        checked = run_agent(question, deep=True)
        t_checked = time.perf_counter() - t
        # The agent's first attempt, before any checking, IS strict-prompt RAG.
        strict = checked["steps"][0]["answer"]

        rows.append({
            "question": question, "answerable": gold is not None,
            "plain": {"answer": plain, "outcome": outcome(plain, gold), "seconds": round(t_plain, 1)},
            "strict": {"answer": strict, "outcome": outcome(strict, gold)},
            "self_checking": {"answer": checked["answer"], "outcome": outcome(checked["answer"], gold),
                              "seconds": round(t_checked, 1), "retries": checked["retries"],
                              "label": checked["verification"].label},
        })
        print(f"[{i}/{len(OWN_QUESTIONS)}] plain={rows[-1]['plain']['outcome']:<12} "
              f"self-checking={rows[-1]['self_checking']['outcome']:<12} "
              f"retries={checked['retries']}  {question}", flush=True)

    def summary(key: str) -> dict:
        """Count the outcomes of one pipeline."""
        outcomes = [row[key]["outcome"] for row in rows]
        seconds = "-"
        if "seconds" in rows[0][key]:
            total = sum(row[key]["seconds"] for row in rows)
            seconds = round(total / len(rows), 1)
        return {
            "correct": outcomes.count("correct"),
            "hallucinated": outcomes.count("hallucinated"),
            "abstained": outcomes.count("abstained"),
            "seconds": seconds,
        }

    result = {
        "questions": len(rows), "answerable": sum(r["answerable"] for r in rows),
        "pipelines": {"Plain RAG (no abstain rule)": summary("plain"),
                      "Strict-prompt RAG, no checking": summary("strict"),
                      "Self-checking RAG (full check, auto-correct)": summary("self_checking")},
        "retries_used": sum(r["self_checking"]["retries"] for r in rows),
        "rows": rows,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "pipeline_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["pipelines"], indent=2))


if __name__ == "__main__":
    main()
# endregion
