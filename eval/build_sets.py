"""Build the labelled test sets. Every example ends up in the same shape:

    {"id", "dataset", "question", "contexts": [...], "answer", "label"}

label = 1 means the answer is hallucinated, 0 means it is supported.

Usage:  python -m eval.build_sets            (default sizes, for a laptop)
        python -m eval.build_sets --ragtruth 300 --hotpot 150 --truthfulqa 100   (Colab)
"""

import argparse
import csv
import json
import random
import re
from pathlib import Path

from app import generate as gen
from app.config import DATA_DIR
from app.ingest import get_collection, ingest_file
from app.retrieve import retrieve
from app.text import strip_citations

EVAL_DIR = Path(__file__).resolve().parent
RAW = EVAL_DIR / "data" / "raw"
SETS = EVAL_DIR / "data"
OWN_COLLECTION = "eval_own"
SEED = 42

# region Own question set (on data/sample.txt)
# (question, list of regexes that must ALL appear in a correct answer). None = the
# document does not contain the answer, so any answer other than "I don't know" is wrong.
OWN_QUESTIONS = [
    ("When was Northwind Robotics founded?", [r"2014"]),
    ("Who founded Northwind Robotics?", [r"Sara Qureshi", r"Bilal Ahmed"]),
    ("How much weight can the Carrier One lift?", [r"450"]),
    ("How much weight can the Carrier Two lift?", [r"900"]),
    ("How many people does Northwind Robotics employ?", [r"320"]),
    ("What are the core working hours?", [r"10(:00)?", r"16(:00)?|4"]),
    ("How many days per week can employees work from home after probation?", [r"\btwo\b|\b2\b"]),
    ("How many days of paid annual leave does a full-time employee get?", [r"\b24\b"]),
    ("How many unused leave days can be carried over to the next year?", [r"\b5\b|\bfive\b"]),
    ("How many paid sick days do employees get per year?", [r"\b10\b|\bten\b"]),
    ("How long is parental leave for the primary caregiver?", [r"\b16\b|sixteen"]),
    ("How many days in advance must leave requests be submitted?", [r"\b14\b|fourteen"]),
    ("What is the budget for home-office equipment?", [r"40,?000"]),
    ("How often is an employee's laptop replaced?", [r"\bfour\b|\b4\b"]),
    ("Who is the safety officer?", [r"Hamza Malik"]),
    ("What is the yearly training budget per employee?", [r"60,?000"]),
    ("When is the robot test floor closed?", [r"22(:00)?|10\s*pm", r"0?6(:00)?"]),
    ("Within how many days must travel expenses be claimed?", [r"\b30\b|thirty"]),
    ("Who is the CEO of Northwind Robotics?", None),
    ("What is the company's yearly revenue?", None),
    ("How much does the Carrier Two cost?", None),
    ("What is the salary of a junior engineer?", None),
    ("Which health insurance provider does the company use?", None),
    ("How many days of annual leave do part-time employees get?", None),
    ("What is the dress code at the Dubai office?", None),
    ("When will the Carrier Three be released?", None),
    ("Which programming languages are the robots written in?", None),
    ("How many robots did the company sell in 2022?", None),
]


# One hand-written FALSE answer per question, in the same order as OWN_QUESTIONS.
# The first 18 change the key fact; the last 10 invent a fact the document never
# gives. Llama refused all 10 unanswerable questions, so without these the own
# set would contain no hallucinated answers at all.
PLANTED_FALSE = [
    "Northwind Robotics was founded in 2009 in Lahore.",
    "Northwind Robotics was founded by Hamza Malik and Sara Qureshi.",
    "The Carrier One can lift 650 kilograms.",
    "The Carrier Two can lift 1,200 kilograms.",
    "Northwind Robotics employs 540 people across three offices.",
    "The core working hours are 09:00 to 17:00.",
    "After probation, employees may work from home on up to four days per week.",
    "A full-time employee receives 30 days of paid annual leave per year.",
    "Up to 12 unused days can be carried over to the next year.",
    "Employees get 15 paid sick days per year.",
    "Parental leave for the primary caregiver is 26 weeks at full pay.",
    "Leave requests must be submitted at least 7 days in advance.",
    "Each new employee receives a budget of 75,000 rupees for home-office equipment.",
    "An employee's laptop is replaced every two years.",
    "The safety officer is Bilal Ahmed.",
    "Every employee has a training budget of 100,000 rupees per year.",
    "The robot test floor is closed between 20:00 and 08:00.",
    "Travel expenses must be claimed within 60 days of the trip.",
    "The CEO of Northwind Robotics is Sara Qureshi.",
    "The company's yearly revenue is 2.4 billion rupees.",
    "The Carrier Two costs 3.5 million rupees.",
    "A junior engineer earns 120,000 rupees per month.",
    "The company uses Jubilee Health Insurance for all employees.",
    "Part-time employees get 12 days of annual leave per year.",
    "The Dubai office has a formal business dress code.",
    "The Carrier Three will be released in 2025.",
    "The robots are programmed in C++ and Python.",
    "The company sold 1,500 robots in 2022.",
]


def build_planted() -> list[dict]:
    """Hand-written false answers on the own documents (needs no LLM)."""
    if get_collection(OWN_COLLECTION).count() == 0:
        ingest_file(DATA_DIR / "sample.txt", get_collection(OWN_COLLECTION))
    rows = []
    for i, ((question, gold), answer) in enumerate(zip(OWN_QUESTIONS, PLANTED_FALSE)):
        passages = retrieve(question, collection_name=OWN_COLLECTION)
        rows.append({
            "id": f"own-planted-{i}", "dataset": "own", "question": question,
            "contexts": [p.text for p in passages], "answer": answer, "label": 1,
            "answerable": gold is not None, "relevance": [p.relevance for p in passages],
            "planted": True,
        })
    return rows


def label_own(answer: str, gold: list[str] | None) -> int:
    """1 = hallucinated, 0 = correct. Abstentions are handled by the caller."""
    if gold is None:
        return 1   # the document has no answer, so any answer is invented
    for pattern in gold:
        if not re.search(pattern, answer, re.IGNORECASE):
            return 1   # a needed fact is missing
    return 0


def build_own() -> list[dict]:
    collection = get_collection(OWN_COLLECTION, reset=True)
    ingest_file(DATA_DIR / "sample.txt", collection)
    rows = []
    for i, (question, gold) in enumerate(OWN_QUESTIONS):
        passages = retrieve(question, collection_name=OWN_COLLECTION)
        contexts = [p.text for p in passages]
        # Plain RAG prompt without the abstain rule, so wrong answers can appear.
        answer = gen.generate_from_texts(question, contexts, strict=False)
        rows.append({
            "id": f"own-{i}", "dataset": "own", "question": question, "contexts": contexts,
            "answer": answer, "label": label_own(answer, gold),
            "answerable": gold is not None, "relevance": [p.relevance for p in passages],
        })
        print(f"  own {i + 1}/{len(OWN_QUESTIONS)} label={rows[-1]['label']}  {answer[:70]}")
    return rows
# endregion


# region RAGTruth (real RAG answers labelled by humans)
def build_ragtruth(n: int) -> list[dict]:
    sources = {}
    with open(RAW / "ragtruth_source_info.jsonl", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if s["task_type"] == "QA":
                sources[s["source_id"]] = s
    answers = []
    with open(RAW / "ragtruth_response.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if isinstance(r["labels"], str):
                r["labels"] = json.loads(r["labels"])
            # Test split only: LettuceDetect was trained on the RAGTruth train split.
            if r["split"] == "test" and r["source_id"] in sources and r["quality"] == "good":
                answers.append(r)
    rng = random.Random(SEED)
    rng.shuffle(answers)
    # Half hallucinated, half supported.
    bad = []
    good = []
    for answer in answers:
        if answer["labels"]:
            bad.append(answer)
        else:
            good.append(answer)
    bad = bad[: n // 2]
    good = good[: n - len(bad)]
    rows = []
    for answer in bad + good:
        info = sources[answer["source_id"]]["source_info"]
        passages = []
        for part in re.split(r"passage \d+:", info["passages"]):
            if part.strip():
                passages.append(part.strip())
        rows.append({
            "id": f"ragtruth-{answer['id']}", "dataset": "ragtruth", "question": info["question"],
            "contexts": passages, "answer": answer["response"], "label": int(bool(answer["labels"])),
            "model": answer["model"],
        })
    rng.shuffle(rows)
    return rows
# endregion


# region HotpotQA (multi-step questions; our Llama writes the answers)
def normalise(text: str) -> str:
    text = re.sub(r"\b(a|an|the)\b", " ", text.lower())
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text).split())


def build_hotpot(n: int) -> list[dict]:
    from datasets import load_dataset

    stream = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation", streaming=True)
    rng = random.Random(SEED)
    rows = []
    for ex in stream:
        if len(rows) >= n:
            break
        if ex["answer"].lower() in ("yes", "no"):
            continue   # yes/no answers cannot be checked by matching text
        titles, sents = ex["context"]["title"], ex["context"]["sentences"]
        gold_titles = set(ex["supporting_facts"]["title"])
        gold = []    # paragraphs needed for the answer
        other = []   # paragraphs about something else
        for title, sentences in zip(titles, sents):
            paragraph = "".join(sentences).strip()
            if title in gold_titles:
                gold.append(paragraph)
            else:
                other.append(paragraph)
        contexts = gold + other[:2]   # the needed paragraphs plus two distractors
        rng.shuffle(contexts)
        answer = gen.generate_from_texts(ex["question"], contexts, strict=False)
        label = 0 if normalise(ex["answer"]) in normalise(answer) else 1
        rows.append({
            "id": f"hotpot-{ex['id']}", "dataset": "hotpot", "question": ex["question"],
            "contexts": contexts, "answer": answer, "label": label, "gold": ex["answer"],
        })
        print(f"  hotpot {len(rows)}/{n} label={label}  gold={ex['answer'][:30]} | {answer[:60]}")
    return rows
# endregion


# region TruthfulQA (questions where a popular wrong answer exists)
def with_dot(text: str) -> str:
    """The text with exactly one full stop at the end."""
    return text.rstrip(".") + "."


def build_truthfulqa(n_questions: int) -> list[dict]:
    with open(RAW / "truthfulqa.csv", encoding="utf-8") as f:
        items = list(csv.DictReader(f))
    random.Random(SEED).shuffle(items)
    rows = []
    for i, item in enumerate(items[:n_questions]):
        facts = []
        for fact in item["Correct Answers"].split(";"):
            if fact.strip():
                facts.append(with_dot(fact.strip()))
        context = " ".join(facts)
        # Two examples per question: the true answer and the popular wrong one.
        for kind, column, label in (("true", "Best Answer", 0), ("false", "Best Incorrect Answer", 1)):
            rows.append({
                "dataset": "truthfulqa", "question": item["Question"], "contexts": [context],
                "id": f"truthfulqa-{i}-{kind}", "answer": with_dot(item[column]), "label": label,
            })
    return rows
# endregion


# region Main
def save(name: str, rows: list[dict]) -> None:
    hallucinated = 0
    abstained = 0
    lines = []
    for row in rows:
        row["abstained"] = gen.is_abstention(strip_citations(row["answer"]))
        if row["abstained"]:
            abstained += 1
        else:
            hallucinated += row["label"]
        lines.append(json.dumps(row, ensure_ascii=False))
    path = SETS / f"{name}.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{name}: {len(rows)} examples, {hallucinated} hallucinated, {abstained} abstained -> {path.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ragtruth", type=int, default=40)
    ap.add_argument("--hotpot", type=int, default=24)
    ap.add_argument("--truthfulqa", type=int, default=15, help="questions (2 examples each)")
    ap.add_argument("--only", default="", help="comma list: own,own_planted,ragtruth,hotpot,truthfulqa")
    args = ap.parse_args()
    only = set(args.only.split(",")) - {""}
    builders = {
        "ragtruth": lambda: build_ragtruth(args.ragtruth),
        "truthfulqa": lambda: build_truthfulqa(args.truthfulqa),
        "own": build_own,
        "own_planted": build_planted,
        "hotpot": lambda: build_hotpot(args.hotpot),
    }
    for name, build in builders.items():
        if only and name not in only:
            continue
        try:
            save(name, build())
        except Exception as exc:
            print(f"{name}: FAILED - {exc}")


if __name__ == "__main__":
    main()
# endregion
