"""Experiment for the paper: how should an answer be cut into claims before NLI?

Data: RAGTruth, question answering. "dev" = a sample of the train split (used for
choices), "test" = every good answer of the test split (used only for reporting).

Four ways to cut the same answer:
    naive     sentences by punctuation only ("2." can become a claim)
    lines     list items stay whole, the line above a list is not a claim
    short     like "lines", but short items also get the line above them (used in the app)
    always    like "lines", but every item gets the line above it

Usage:  python -m eval.paper_nli --split dev
        python -m eval.paper_nli --split test
        python -m eval.paper_nli --split test --others       (LettuceDetect, retrieval)
        python -m eval.paper_nli --split test --judge 200    (Llama judge on a random part)
Results: eval/results/paper/<split>_<part>.jsonl. Can be stopped and started again.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

from app import detectors, text
from app.config import settings
from app.detectors import nli
from eval.run_detectors import read_jsonl, trim

EVAL_DIR = Path(__file__).resolve().parent
RAW = EVAL_DIR / "data" / "raw"
OUT = EVAL_DIR / "results" / "paper"
SEED = 42
DEV_SIZE = 300
WAYS = ["naive", "lines", "short", "always"]


# region Data
def load_answers(split: str) -> list[dict]:
    sources = {}
    for row in read_jsonl(RAW / "ragtruth_source_info.jsonl"):
        if row["task_type"] == "QA":
            sources[row["source_id"]] = row["source_info"]

    answers = []
    wanted = "train" if split == "dev" else "test"
    for row in read_jsonl(RAW / "ragtruth_response.jsonl"):
        if row["split"] != wanted or row["quality"] != "good" or row["source_id"] not in sources:
            continue
        labels = row["labels"]
        if isinstance(labels, str):
            labels = json.loads(labels)
        info = sources[row["source_id"]]
        passages = []
        for part in re.split(r"passage \d+:", info["passages"]):
            if part.strip():
                passages.append(part.strip())
        answers.append({"id": row["id"], "source": row["source_id"], "model": row["model"],
                        "question": info["question"], "contexts": trim(passages),
                        "answer": row["response"], "label": int(bool(labels))})

    answers.sort(key=lambda a: str(a["id"]))
    random.Random(SEED).shuffle(answers)
    return answers[:DEV_SIZE] if split == "dev" else answers
# endregion


# region Cutting answers into claims
def naive_split(answer: str) -> list[tuple[int, int, str]]:
    """The splitter used in our first version."""
    positions = []
    start = 0
    for match in text.SENTENCE_END.finditer(answer):
        positions.append((start, match.end()))
        start = match.end()
    if start < len(answer):
        positions.append((start, len(answer)))
    sentences = []
    for start, end in positions:
        piece = answer[start:end].strip()
        if text.CITATION.sub("", piece).strip(" .!?"):
            sentences.append((start, end, piece))
    return sentences


def cut(answer: str, way: str) -> list[tuple[int, int, str]]:
    """Claims as (start, end, claim)."""
    if way == "naive":
        return [(start, end, text.strip_citations(piece)) for start, end, piece in naive_split(answer)]
    limits = {"lines": 0, "short": 8, "always": 10_000}
    text.SHORT_ITEM_WORDS = limits[way]
    claims = text.make_claims(text.split_sentences(answer))
    return [(start, end, claim) for start, end, piece, claim in claims]


def count_items(answer: str) -> int:
    """How many list items the answer has."""
    return sum(text.LIST_MARK.match(line) is not None for line in answer.splitlines())
# endregion


# region Scoring
def nli_risks(contexts: list[str], claims: list[str]) -> dict[str, float]:
    """Risk of every different claim, with the same steps as app/detectors/nli.py."""
    unique = list(dict.fromkeys(claims))
    if not unique:
        return {}
    inp = detectors.CheckInput(question="", answer="", spans=[], sentences=unique, contexts=contexts)
    return dict(zip(unique, nli.run(inp).sentence_risks))


def score_nli(example: dict) -> dict:
    cuts = {way: cut(example["answer"], way) for way in WAYS}
    all_claims = []
    for way in WAYS:
        all_claims.extend(claim for start, end, claim in cuts[way])
    risks = nli_risks(example["contexts"], all_claims)
    row = {"items": count_items(example["answer"]), "words": len(example["answer"].split()), "ways": {}}
    for way in WAYS:
        row["ways"][way] = [risks[claim] for start, end, claim in cuts[way]]
    return row


def score_methods(example: dict, methods: list[str]) -> dict:
    claims = cut(example["answer"], "short")
    inp = detectors.CheckInput(
        question=example["question"], answer=example["answer"],
        spans=[(start, end) for start, end, claim in claims],
        sentences=[claim for start, end, claim in claims], contexts=example["contexts"])
    results = detectors.run_methods(inp, methods)
    for name in [m for m in methods if m not in results]:
        results.update(detectors.run_methods(inp, [name]))   # try once more
    row = {}
    for name, result in results.items():
        row[name] = {"risks": result.sentence_risks, "seconds": result.seconds}
        if name == "judge":
            row[name]["reply"] = result.extra["reply"]
    return row
# endregion


# region Main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--others", action="store_true")
    ap.add_argument("--judge", type=int, default=0)
    args = ap.parse_args()

    part = "judge" if args.judge else "others" if args.others else "nli"
    examples = load_answers(args.split)
    if args.judge:
        examples = examples[: args.judge]   # the order is already random
        settings.num_predict = 400          # room for long verdict lists
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.split}_{part}.jsonl"
    done = {row["id"] for row in read_jsonl(path)} if path.exists() else set()
    todo = [e for e in examples if e["id"] not in done]
    print(f"{path.name}: {len(done)} done, {len(todo)} to do", flush=True)

    started = time.perf_counter()
    for i, example in enumerate(todo, start=1):
        t = time.perf_counter()
        if part == "nli":
            scores = score_nli(example)
        elif part == "others":
            scores = score_methods(example, ["lettuce", "retrieval"])
        else:
            scores = score_methods(example, ["judge"])
        row = {"id": example["id"], "source": example["source"], "model": example["model"],
               "label": example["label"], **scores, "seconds": round(time.perf_counter() - t, 2)}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if i % 20 == 0 or i == len(todo):
            left = (len(todo) - i) * (time.perf_counter() - started) / i / 60
            print(f"[{i}/{len(todo)}] about {left:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
# endregion
