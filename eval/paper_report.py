"""Turn the paper experiment into numbers, following docs/paper/PROTOCOL.md.

Reads   eval/results/paper/*.jsonl
Writes  eval/results/paper/numbers.json

Usage:  python -m eval.paper_report
"""

import json

import numpy as np
from scipy.stats import rankdata

from app.score import aggregate
from eval.paper_nli import EVAL_DIR, OUT, WAYS, cut, load_answers
from eval.report import best_threshold
from eval.run_detectors import read_jsonl

SEED = 42
DRAWS = 2000
FOLDS = 5


# region Loading
def load(split: str) -> list[dict]:
    """NLI scores of a split. On test the other methods are added to each row."""
    rows = read_jsonl(OUT / f"{split}_nli.jsonl")
    if split == "test":
        for part in ("others", "judge"):
            found = {r["id"]: r for r in read_jsonl(OUT / f"test_{part}.jsonl")}
            for row in rows:
                for name in ("lettuce", "retrieval", "judge"):
                    if name in found.get(row["id"], {}):
                        row[name] = found[row["id"]][name]
    return rows


def column(rows: list[dict], name: str) -> np.ndarray:
    """One number per answer. name examples: "nli:short:max", "lettuce", "words"."""
    if name.startswith("nli:"):
        _, way, mode = name.split(":")
        return np.array([aggregate(r["ways"][way], mode) for r in rows])
    if name.startswith("claims:"):
        return np.array([len(r["ways"][name.split(":")[1]]) for r in rows], dtype=float)
    if name == "words":
        return np.array([r["words"] for r in rows], dtype=float)
    return np.array([max(r[name]["risks"]) for r in rows])


def labels_and_sources(rows) -> tuple[np.ndarray, np.ndarray]:
    return np.array([r["label"] for r in rows]), np.array([r["source"] for r in rows])
# endregion


# region Measuring
def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    ranks = rankdata(scores)
    good = int((labels == 0).sum())
    bad = len(labels) - good
    return float((ranks[labels == 1].sum() - bad * (bad + 1) / 2) / (good * bad))


def draws(sources: np.ndarray) -> list[np.ndarray]:
    """Bootstrap samples of whole questions (several answers share one question)."""
    rng = np.random.default_rng(SEED)
    names = np.unique(sources)
    places = [np.flatnonzero(sources == name) for name in names]
    samples = []
    for _ in range(DRAWS):
        picked = rng.integers(0, len(names), len(names))
        samples.append(np.concatenate([places[i] for i in picked]))
    return samples


def interval(values) -> list[float]:
    return [round(float(np.percentile(values, 2.5)), 3), round(float(np.percentile(values, 97.5)), 3)]


def ranking(labels, sources, scores) -> dict:
    """AUROC with its 95% interval."""
    values = [auroc(labels[d], scores[d]) for d in draws(sources)]
    return {"auroc": round(auroc(labels, scores), 3), "ci": interval(values)}


def difference(labels, sources, new, old) -> dict:
    """Paired comparison of two scores on the same answers."""
    values = np.array([auroc(labels[d], new[d]) - auroc(labels[d], old[d]) for d in draws(sources)])
    tail = min((values <= 0).sum(), (values >= 0).sum()) + 1
    return {"diff": round(auroc(labels, new) - auroc(labels, old), 3), "ci": interval(values),
            "p": round(float(min(1.0, 2 * tail / (DRAWS + 1))), 4)}


def folds(sources: np.ndarray) -> list[np.ndarray]:
    names = np.unique(sources)
    np.random.default_rng(SEED).shuffle(names)
    return [np.flatnonzero(np.isin(sources, names[i::FOLDS])) for i in range(FOLDS)]


def prf(labels, flagged) -> dict:
    caught = int((flagged & (labels == 1)).sum())
    precision = caught / max(int(flagged.sum()), 1)
    recall = caught / max(int(labels.sum()), 1)
    f1 = 2 * caught / max(int(flagged.sum()) + int(labels.sum()), 1)
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def crossfit(labels, sources, scores) -> dict:
    """Threshold from four folds, used on the fifth."""
    flagged = np.zeros(len(labels), dtype=bool)
    for test in folds(sources):
        train = np.setdiff1d(np.arange(len(labels)), test)
        flagged[test] = np.round(scores[test], 3) >= best_threshold(labels[train], scores[train])
    result = prf(labels, flagged)
    result["f1_ci"] = interval([prf(labels[d], flagged[d])["f1"] for d in draws(sources)])
    return result


def crossfit_mix(labels, sources, parts: list[np.ndarray]) -> tuple[np.ndarray, list]:
    """Weights (steps of 0.1, best AUROC) from four folds, used on the fifth."""
    matrix = np.stack(parts, axis=1)
    mixes = [m for m in np.ndindex(*[11] * len(parts)) if sum(m) == 10]
    scores = np.zeros(len(labels))
    chosen = []
    for test in folds(sources):
        train = np.setdiff1d(np.arange(len(labels)), test)
        best = max(mixes, key=lambda m: auroc(labels[train], matrix[train] @ (np.array(m) / 10)))
        chosen.append([w / 10 for w in best])
        scores[test] = matrix[test] @ (np.array(best) / 10)
    return scores, chosen


def measure(rows, systems: dict) -> dict:
    labels, sources = labels_and_sources(rows)
    result = {"n": len(rows), "hallucinated": int(labels.sum()), "questions": len(set(sources))}
    result["flag everything f1"] = prf(labels, np.ones(len(rows), dtype=bool))["f1"]
    for name, scores in systems.items():
        result[name] = {**ranking(labels, sources, scores), **crossfit(labels, sources, scores)}
    return result


def compare_ways(rows) -> dict:
    labels, sources = labels_and_sources(rows)
    result = {"n": len(rows), "hallucinated": int(labels.sum())}
    for mode in ("max", "mean", "blend"):
        base = column(rows, f"nli:naive:{mode}")
        for way in WAYS:
            scores = column(rows, f"nli:{way}:{mode}")
            result[f"{way}:{mode}"] = ranking(labels, sources, scores)
            if way != "naive":
                result[f"{way}-naive:{mode}"] = difference(labels, sources, scores, base)
    return result
# endregion


# region Describing the data
def describe(split: str, rows) -> dict:
    """Lists, claims and the pieces that are only a list number."""
    answers = {a["id"]: a["answer"] for a in load_answers(split)}
    result = {"answers": len(rows), "lists": sum(r["items"] >= 2 for r in rows),
              "hallucinated": sum(r["label"] for r in rows),
              "hallucinated lists": sum(r["label"] for r in rows if r["items"] >= 2),
              "claims": {w: sum(len(r["ways"][w]) for r in rows) for w in WAYS}}
    broken = 0
    answers_with = 0
    risky = 0
    for row in rows:
        pieces = cut(answers[row["id"]], "naive")
        bad = []
        for (start, end, claim), risk in zip(pieces, row["ways"]["naive"]):
            if not any(c.isalpha() for c in claim):
                bad.append(risk)
        broken += len(bad)
        answers_with += bool(bad)
        risky += sum(risk >= 0.5 for risk in bad)
    result["pieces without letters"] = {"pieces": broken, "answers": answers_with, "risk >= 0.5": risky}
    result["ways differ"] = sum(r["ways"]["naive"] != r["ways"]["short"] for r in rows)
    result["mean words"] = round(float(np.mean([r["words"] for r in rows])), 1)
    return result


def describe_judge(rows) -> dict:
    """How often the judge gave a wrong number of verdicts."""
    wrong = 0
    for row in rows:
        try:
            count = len(json.loads(row["judge"]["reply"])["verdicts"])
        except (ValueError, KeyError, TypeError):
            count = -1
        wrong += count != len(row["judge"]["risks"])
    return {"answers": len(rows), "wrong number of verdicts": wrong}
# endregion


# region Systems
def systems_of(rows, judge=False) -> tuple[dict, dict]:
    """Every system's score for the answers, and the weights of the tuned mixes."""
    found = {"NLI naive": column(rows, "nli:naive:max"), "NLI short": column(rows, "nli:short:max"),
             "NLI short (mean)": column(rows, "nli:short:mean"),
             "LettuceDetect": column(rows, "lettuce"), "retrieval": column(rows, "retrieval"),
             "words": column(rows, "words"), "claims": column(rows, "claims:short")}
    labels, sources = labels_and_sources(rows)
    names = ["NLI short", "LettuceDetect", "retrieval"]
    if judge:
        found["judge"] = column(rows, "judge")
        found["formula without consistency"] = (0.5 * found["NLI short"] + 0.2 * found["judge"]) / 0.7
        names.append("judge")
    no_lettuce = [n for n in names if n != "LettuceDetect"]
    found["tuned mix"], chosen = crossfit_mix(labels, sources, [found[n] for n in names])
    found["tuned mix without LettuceDetect"], chosen2 = crossfit_mix(
        labels, sources, [found[n] for n in no_lettuce])
    return found, {"mix order": names, "weights": chosen, "weights without LettuceDetect": chosen2}


PAIRS = [("NLI short", "words"), ("NLI short", "claims"), ("LettuceDetect", "NLI short"),
         ("LettuceDetect", "words"), ("tuned mix", "LettuceDetect"),
         ("tuned mix without LettuceDetect", "NLI short")]


def compare_systems(rows, found) -> dict:
    labels, sources = labels_and_sources(rows)
    result = {}
    for a, b in PAIRS:
        result[f"{a} - {b}"] = difference(labels, sources, found[a], found[b])
    return result
# endregion


# region Main
def main() -> None:
    numbers = {}
    dev = load("dev")
    test = load("test")
    seen = {str(r["id"]).removeprefix("ragtruth-") for r in read_jsonl(EVAL_DIR / "data" / "ragtruth.jsonl")}
    parts = {"dev": dev, "test": test,
             "dev lists": [r for r in dev if r["items"] >= 2],
             "test lists": [r for r in test if r["items"] >= 2],
             "test not lists": [r for r in test if r["items"] < 2],
             "test without earlier 40": [r for r in test if str(r["id"]) not in seen]}

    numbers["data"] = {"dev": describe("dev", dev), "test": describe("test", test)}
    numbers["ways"] = {name: compare_ways(rows) for name, rows in parts.items()}

    for title in ("test", "test lists", "test not lists", "test without earlier 40"):
        found, extra = systems_of(parts[title])
        numbers[f"systems {title}"] = {**measure(parts[title], found), **extra}
        numbers[f"paired {title}"] = compare_systems(parts[title], found)

    judged = [r for r in test if "judge" in r]
    found, extra = systems_of(judged, judge=True)
    numbers["systems judge subset"] = {**measure(judged, found), **extra, **describe_judge(judged)}

    numbers["seconds"] = {"NLI, four ways": round(float(np.median([r["seconds"] for r in test])), 2)}
    for name in ("lettuce", "retrieval", "judge"):
        seconds = [r[name]["seconds"] for r in test if name in r]
        numbers["seconds"][name] = round(float(np.median(seconds)), 2)

    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    print("written numbers.json")


if __name__ == "__main__":
    main()
# endregion
