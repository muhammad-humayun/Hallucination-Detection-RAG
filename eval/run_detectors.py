"""Run every detection method on every test example and save the raw results.

Results go to eval/results/scores.jsonl, one line per example. The script can
be stopped and started again: examples already in the file are skipped.

Usage:  python -m eval.run_detectors [--limit N] [--methods nli,lettuce,...]
"""

import argparse
import json
import time
from itertools import zip_longest
from pathlib import Path

from app import detectors
from app.text import make_claims, split_sentences

EVAL_DIR = Path(__file__).resolve().parent
SETS = EVAL_DIR / "data"
SCORES = EVAL_DIR / "results" / "scores.jsonl"
ALL_METHODS = ["nli", "lettuce", "retrieval", "consistency", "judge"]
MAX_CONTEXT_WORDS = 1500   # keeps prompts inside the model's context window


# region Loading
def read_jsonl(path: Path) -> list[dict]:
    """A .jsonl file holds one JSON object per line."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            rows.append(json.loads(line))
    return rows


def load_examples() -> list[dict]:
    """All test sets, taken in turns, so a stopped run still covers every set."""
    all_sets = []
    for path in sorted(SETS.glob("*.jsonl")):
        all_sets.append(read_jsonl(path))

    examples = []
    for group in zip_longest(*all_sets):   # one example from each set
        for example in group:
            if example is not None:
                examples.append(example)
    return examples


def done_ids() -> set[str]:
    """Ids that already have a score (so they are skipped)."""
    if not SCORES.exists():
        return set()
    return {row["id"] for row in read_jsonl(SCORES)}


def trim(contexts: list[str]) -> list[str]:
    """Keep at most MAX_CONTEXT_WORDS words in total."""
    kept = []
    words_left = MAX_CONTEXT_WORDS
    for context in contexts:
        words = context.split()[:words_left]
        if words:
            kept.append(" ".join(words))
            words_left -= len(words)
    return kept
# endregion


# region Scoring
def score_example(ex: dict, methods: list[str]) -> dict:
    """Run all methods on one example."""
    row = {"id": ex["id"], "dataset": ex["dataset"], "label": ex["label"],
           "abstained": ex.get("abstained", False), "methods": {}}
    sentences = make_claims(split_sentences(ex["answer"]))
    if row["abstained"] or not sentences:
        return row

    positions = []
    texts = []
    for start, end, text, claim in sentences:
        positions.append((start, end))
        texts.append(claim)
    inp = detectors.CheckInput(question=ex["question"], answer=ex["answer"], spans=positions,
                               sentences=texts, contexts=trim(ex["contexts"]),
                               relevance=ex.get("relevance"))
    results = detectors.run_methods(inp, methods)

    # A method can fail when memory is short, so try failed ones once more.
    failed = []
    for method in methods:
        if method not in results:
            failed.append(method)
    if failed:
        results.update(detectors.run_methods(inp, failed))

    for name, result in results.items():
        saved = {"sentence_risks": result.sentence_risks, "seconds": result.seconds}
        if name == "consistency":
            saved["pairs"] = result.extra["pairs"]
            saved["abstained"] = result.extra["abstained"]
        row["methods"][name] = saved
    row["n_sentences"] = len(sentences)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="stop after N new examples")
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    args = ap.parse_args()
    methods = [m for m in args.methods.split(",") if m]

    SCORES.parent.mkdir(parents=True, exist_ok=True)
    seen = done_ids()
    todo = [ex for ex in load_examples() if ex["id"] not in seen]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(seen)} done, {len(todo)} to do", flush=True)

    started = time.perf_counter()
    for i, ex in enumerate(todo, start=1):
        t = time.perf_counter()
        row = score_example(ex, methods)
        with SCORES.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        elapsed = time.perf_counter() - started
        left = (len(todo) - i) * elapsed / i / 60
        print(f"[{i}/{len(todo)}] {ex['id']} label={ex['label']} {time.perf_counter() - t:.0f}s "
              f"(about {left:.0f} min left)", flush=True)


if __name__ == "__main__":
    main()
# endregion
