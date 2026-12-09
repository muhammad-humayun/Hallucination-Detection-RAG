"""Find the wrong predictions of every system, for the Error analysis page.

Two kinds of mistake:
    Missed      - the answer is hallucinated, but the system did not flag it
    False alarm - the answer is fine, but the system flagged it

eval/report.py saves the list to results/errors.json. Only TEST examples are
used. The group's own explanations are kept in results/reviews.json.
"""

import json
from collections import Counter
from pathlib import Path

from app.text import split_sentences

RESULTS = Path(__file__).resolve().parent / "results"
ERRORS_FILE = RESULTS / "errors.json"
REVIEWS_FILE = RESULTS / "reviews.json"

# Reasons the group can choose from.
REASONS = [
    "Not reviewed",
    "The label is wrong",
    "Numbers or names confused",
    "Paraphrase not understood",
    "Text is a list or table",
    "Needs several passages together",
    "Only a small part is wrong",
    "Method or model too weak",
    "Other",
]


# region Finding mistakes
def mistake_type(label: int, flagged: bool) -> str | None:
    """label: 1 = hallucinated. Returns None when the prediction is correct."""
    if label == 1 and not flagged:
        return "Missed"
    if label == 0 and flagged:
        return "False alarm"
    return None


def sentence_table(answer: str, methods: dict) -> list[dict]:
    """Every sentence of the answer with the risk each method gave it."""
    table = []
    for i, (start, end, text) in enumerate(split_sentences(answer)):
        risks = {}
        for name, result in methods.items():
            if i < len(result["sentence_risks"]):
                risks[name] = result["sentence_risks"][i]
        table.append({"text": text, "risks": risks})
    return table


def build_rows(test_rows: list[dict], examples: dict, systems: dict) -> list[dict]:
    """One row per test example.

    systems: name -> {"scores": one score per test row, "threshold": number}"""
    rows = []
    for i, test_row in enumerate(test_rows):
        example = examples[test_row["id"]]
        verdicts = {}
        for name, system in systems.items():
            risk = float(system["scores"][i])
            flagged = risk >= system["threshold"]
            verdicts[name] = {
                "score": round(risk, 3),
                "threshold": round(float(system["threshold"]), 3),
                "flagged": bool(flagged),
                "mistake": mistake_type(test_row["label"], flagged),
            }
        rows.append({
            "id": test_row["id"],
            "dataset": test_row["dataset"],
            "label": test_row["label"],
            "planted": example.get("planted", False),
            "question": example["question"],
            "answer": example["answer"],
            "contexts": example["contexts"],
            "gold": example.get("gold"),
            "verdicts": verdicts,
            "sentences": sentence_table(example["answer"], test_row["methods"]),
        })
    return rows


def save_rows(rows: list[dict], path: Path = ERRORS_FILE) -> None:
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def load_rows(path: Path = ERRORS_FILE) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def mistakes_of(rows: list[dict], system: str, kind: str = "All", dataset: str = "All") -> list[dict]:
    """The wrong predictions of one system."""
    found = []
    for row in rows:
        mistake = row["verdicts"][system]["mistake"]
        if mistake is None:
            continue
        if kind != "All" and mistake != kind:
            continue
        if dataset != "All" and row["dataset"] != dataset:
            continue
        found.append(row)
    return found


def summary(rows: list[dict], system: str) -> list[dict]:
    """Mistakes of one system, counted per dataset."""
    datasets = sorted({row["dataset"] for row in rows})
    table = []
    for dataset in datasets:
        mistakes = Counter()
        total = 0
        for row in rows:
            if row["dataset"] == dataset:
                total += 1
                mistakes[row["verdicts"][system]["mistake"]] += 1
        table.append({"Dataset": dataset, "Test answers": total, "Correct": mistakes[None],
                      "Missed": mistakes["Missed"], "False alarm": mistakes["False alarm"]})
    return table


def who_was_right(row: dict) -> tuple[list[str], list[str]]:
    """Names of the systems that judged this answer correctly and wrongly."""
    right = []
    wrong = []
    for name, verdict in row["verdicts"].items():
        if verdict["mistake"] is None:
            right.append(name)
        else:
            wrong.append(name)
    return right, wrong
# endregion


# region The group's reviews
def load_reviews(path: Path = REVIEWS_FILE) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def review_key(system: str, example_id: str) -> str:
    return f"{system} | {example_id}"


def save_review(system: str, example_id: str, reason: str, note: str, path: Path = REVIEWS_FILE) -> None:
    """Save one explanation. Reviews never change the measured numbers."""
    reviews = load_reviews(path)
    reviews[review_key(system, example_id)] = {"reason": reason, "note": note.strip()}
    path.write_text(json.dumps(reviews, ensure_ascii=False, indent=1), encoding="utf-8")


def reason_counts(mistakes: list[dict], system: str, reviews: dict) -> dict[str, int]:
    """How often each reason was chosen for these mistakes."""
    counts = Counter()
    for row in mistakes:
        review = reviews.get(review_key(system, row["id"]), {})
        counts[review.get("reason", "Not reviewed")] += 1
    return dict(counts.most_common())
# endregion
