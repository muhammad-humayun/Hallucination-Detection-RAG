"""Study 2 for the paper: do the RAGTruth QA findings hold on the other two RAGTruth tasks?

Tasks: Summary (news articles) and Data2txt (structured business data + reviews).
Answers: good-quality answers of the TEST split, in a fixed random order (seed 42).
Methods: NLI with "short" claims (as in the app), LettuceDetect, and the length baselines.
The protocol is docs/paper/PROTOCOL_v2.md (written before these runs).

Usage:  python -m eval.paper_v2 --task Summary --limit 450
        python -m eval.paper_v2 --task Data2txt --limit 450
        python -m eval.paper_v2 --task Summary --limit 5 --out timing   (timing only)
Results: eval/results/paper/v2_<task>.jsonl. Can be stopped and started again.
"""

import argparse
import json
import random
import time

from app import detectors
from eval.paper_nli import OUT, RAW, SEED, count_items, cut, nli_risks
from eval.run_detectors import read_jsonl, trim


# region Data
def context_text(task: str, info) -> list[str]:
    """The source the answer must follow, as plain text."""
    if task == "Summary":
        return trim([info])
    # Data2txt: the structured data (a dict with business facts and reviews), as written in the prompt.
    return trim([str(info)])


def load_answers(task: str) -> list[dict]:
    sources = {}
    for row in read_jsonl(RAW / "ragtruth_source_info.jsonl"):
        if row["task_type"] == task:
            sources[row["source_id"]] = row["source_info"]
    answers = []
    for row in read_jsonl(RAW / "ragtruth_response.jsonl"):
        if row["split"] != "test" or row["quality"] != "good" or row["source_id"] not in sources:
            continue
        labels = row["labels"]
        if isinstance(labels, str):
            labels = json.loads(labels)
        answers.append({"id": row["id"], "source": row["source_id"], "model": row["model"],
                        "contexts": context_text(task, sources[row["source_id"]]),
                        "answer": row["response"], "label": int(bool(labels))})
    answers.sort(key=lambda a: str(a["id"]))
    random.Random(SEED).shuffle(answers)
    return answers
# endregion


# region Scoring
def score(example: dict) -> dict:
    claims = cut(example["answer"], "short")
    texts = [claim for start, end, claim in claims]
    row = {"items": count_items(example["answer"]), "words": len(example["answer"].split()),
           "claims": len(texts)}

    t = time.perf_counter()
    risks = nli_risks(example["contexts"], texts)
    row["nli"] = {"risks": [risks[c] for c in texts], "seconds": round(time.perf_counter() - t, 2)}

    inp = detectors.CheckInput(question="", answer=example["answer"],
                               spans=[(start, end) for start, end, claim in claims],
                               sentences=texts, contexts=example["contexts"])
    t = time.perf_counter()
    result = detectors.run_methods(inp, ["lettuce"]).get("lettuce")
    if result is None:
        result = detectors.run_methods(inp, ["lettuce"]).get("lettuce")   # try once more
    row["lettuce"] = {"risks": result.sentence_risks if result else None,
                      "seconds": round(time.perf_counter() - t, 2)}
    return row
# endregion


# region Main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["Summary", "Data2txt"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="v2")
    args = ap.parse_args()

    examples = load_answers(args.task)
    if args.limit:
        examples = examples[: args.limit]   # the order is already random
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.out}_{args.task}.jsonl"
    done = {row["id"] for row in read_jsonl(path)} if path.exists() else set()
    todo = [e for e in examples if e["id"] not in done]
    print(f"{path.name}: {len(done)} done, {len(todo)} to do", flush=True)

    started = time.perf_counter()
    for i, example in enumerate(todo, start=1):
        t = time.perf_counter()
        row = {"id": example["id"], "source": example["source"], "model": example["model"],
               "label": example["label"], **score(example), "seconds": round(time.perf_counter() - t, 2)}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if i % 20 == 0 or i == len(todo):
            left = (len(todo) - i) * (time.perf_counter() - started) / i / 60
            print(f"[{i}/{len(todo)}] about {left:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
# endregion
