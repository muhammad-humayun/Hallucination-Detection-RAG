"""Numbers for the second version of the paper, following docs/paper/PROTOCOL_v2.md.

Part A: Study 2 (RAGTruth Summary and Data2txt).  Part B: extra analyses of the QA scores
(hallucination type, generator model, length control, calibration, cost).

Reads   eval/results/paper/test_*.jsonl and v2_*.jsonl, eval/data/raw/ragtruth_response.jsonl
Writes  eval/results/paper/numbers_v2.json
Usage:  python -m eval.paper_v2_report
"""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from app.score import aggregate
from eval.paper_nli import OUT, RAW
from eval.paper_report import (auroc, crossfit, difference, draws, folds, interval, labels_and_sources, load,
                               prf, ranking)
from eval.report import best_threshold
from eval.run_detectors import read_jsonl

SEED = 42
TYPES = ["Evident Conflict", "Subtle Conflict", "Evident Baseless Info", "Subtle Baseless Info"]


# region Loading
def span_types() -> dict[str, set]:
    """Answer id -> set of hallucination types that people marked."""
    found = {}
    for row in read_jsonl(RAW / "ragtruth_response.jsonl"):
        labels = row["labels"]
        if isinstance(labels, str):
            labels = json.loads(labels)
        found[str(row["id"])] = {label["label_type"] for label in labels}
    return found


def qa_rows() -> list[dict]:
    rows = load("test")
    for row in rows:
        row["nli_score"] = aggregate(row["ways"]["short"], "max")
        row["lettuce_score"] = max(row["lettuce"]["risks"])
        row["claims"] = len(row["ways"]["short"])
        row["nli_seconds"] = None   # Study 1 timed the four ways together
        row["lettuce_seconds"] = row["lettuce"]["seconds"]
    return rows


def v2_rows(task: str) -> tuple[list[dict], int]:
    path = OUT / f"v2_{task}.jsonl"
    rows = read_jsonl(path) if path.exists() else []
    kept = []
    for row in rows:
        if row["lettuce"]["risks"] is None:
            continue
        row["nli_score"] = aggregate(row["nli"]["risks"], "max")
        row["lettuce_score"] = aggregate(row["lettuce"]["risks"], "max")
        row["nli_seconds"] = row["nli"]["seconds"]
        row["lettuce_seconds"] = row["lettuce"]["seconds"]
        kept.append(row)
    return kept, len(rows) - len(kept)


def scores_of(rows) -> dict[str, np.ndarray]:
    return {"NLI": np.array([r["nli_score"] for r in rows]),
            "LettuceDetect": np.array([r["lettuce_score"] for r in rows]),
            "words": np.array([r["words"] for r in rows], dtype=float),
            "claims": np.array([r["claims"] for r in rows], dtype=float)}
# endregion


# region Helpers
def flags(labels, sources, scores) -> np.ndarray:
    """Cross-fitted flags: threshold from four folds, used on the fifth (as in Study 1)."""
    flagged = np.zeros(len(labels), dtype=bool)
    for test in folds(sources):
        train = np.setdiff1d(np.arange(len(labels)), test)
        flagged[test] = np.round(scores[test], 3) >= best_threshold(labels[train], scores[train])
    return flagged


def unpaired(rows_a, rows_b, name) -> dict:
    """AUROC(a) - AUROC(b) for two different sets of answers, independent bootstraps."""
    la, sa = labels_and_sources(rows_a)
    lb, sb = labels_and_sources(rows_b)
    xa, xb = scores_of(rows_a)[name], scores_of(rows_b)[name]
    values = [auroc(la[d1], xa[d1]) - auroc(lb[d2], xb[d2]) for d1, d2 in zip(draws(sa), draws(sb))]
    return {"diff": round(auroc(la, xa) - auroc(lb, xb), 3), "ci": interval(values)}


def oof_logistic(labels, sources, features: np.ndarray) -> np.ndarray:
    """Out-of-fold probabilities of a logistic regression (folds over sources)."""
    out = np.zeros(len(labels))
    for test in folds(sources):
        train = np.setdiff1d(np.arange(len(labels)), test)
        model = LogisticRegression(max_iter=1000).fit(features[train], labels[train])
        out[test] = model.predict_proba(features[test])[:, 1]
    return out


def ece(labels, probs, bins=10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        inside = (probs >= edges[i]) & ((probs < edges[i + 1]) if i < bins - 1 else (probs <= 1))
        if inside.any():
            total += inside.mean() * abs(probs[inside].mean() - labels[inside].mean())
    return round(float(total), 3)
# endregion


# region Part A: Study 2
def study2(task: str, rows) -> dict:
    labels, sources = labels_and_sources(rows)
    s = scores_of(rows)
    result = {"n": len(rows), "hallucinated": int(labels.sum()), "sources": len(set(sources)),
              "mean words": round(float(s["words"].mean()), 1),
              "flag everything f1": prf(labels, np.ones(len(rows), dtype=bool))["f1"]}
    for name, scores in s.items():
        result[name] = {**ranking(labels, sources, scores), **crossfit(labels, sources, scores)}
    result["H1 NLI - words"] = difference(labels, sources, s["NLI"], s["words"])
    result["H2 LettuceDetect - NLI"] = difference(labels, sources, s["LettuceDetect"], s["NLI"])
    result["LettuceDetect - words"] = difference(labels, sources, s["LettuceDetect"], s["words"])
    return result
# endregion


# region Part B: extra analyses
def by_type(rows, types) -> dict:
    labels, sources = labels_and_sources(rows)
    s = scores_of(rows)
    negative = labels == 0
    result = {}
    for kind in TYPES:
        has = np.array([kind in types.get(str(r["id"]), set()) for r in rows])
        keep = negative | has
        if has.sum() < 5:
            result[kind] = {"answers": int(has.sum())}
            continue
        entry = {"answers": int(has.sum())}
        for name in ("NLI", "LettuceDetect", "words"):
            flagged = flags(labels, sources, s[name])
            entry[name] = {**ranking(labels[keep], sources[keep], s[name][keep]),
                           "flagged share": round(float(flagged[has].mean()), 3)}
        result[kind] = entry
    return result


def by_model(rows) -> dict:
    result = {}
    for model in sorted({r["model"] for r in rows}):
        part = [r for r in rows if r["model"] == model]
        labels, sources = labels_and_sources(part)
        s = scores_of(part)
        entry = {"answers": len(part), "hallucinated": int(labels.sum()),
                 "mean words": round(float(s["words"].mean()), 1)}
        # Below 10 hallucinated answers, AUROC (and its bootstrap) is too unstable to report.
        if labels.sum() >= 10:
            for name in ("NLI", "LettuceDetect", "words"):
                entry[name] = ranking(labels, sources, s[name])
        result[model] = entry
    result["generator prior"] = generator_prior(rows)
    return result


def generator_prior(rows) -> dict:
    """Baseline that only knows which model wrote the answer: its hallucination rate in the other
    folds. Also: does each detector add to it (cross-fitted logistic regression)?"""
    labels, sources = labels_and_sources(rows)
    models = sorted({r["model"] for r in rows})
    onehot = np.array([[r["model"] == m for m in models] for r in rows], dtype=float)
    prior = oof_logistic(labels, sources, onehot)
    s = scores_of(rows)
    result = {"model only": ranking(labels, sources, prior)}
    for name in ("NLI", "LettuceDetect", "words"):
        both = oof_logistic(labels, sources, np.column_stack([onehot, s[name]]))
        result[f"model + {name}"] = {**ranking(labels, sources, both),
                                     "gain over model": difference(labels, sources, both, prior)}
    return result


def length_control(rows) -> dict:
    labels, sources = labels_and_sources(rows)
    s = scores_of(rows)
    words = s["words"]
    cuts = np.quantile(words, [1 / 3, 2 / 3])
    groups = np.digitize(words, cuts)
    result = {"tercile limits (words)": [float(c) for c in cuts], "terciles": {}}
    for g, name in enumerate(["short", "middle", "long"]):
        inside = groups == g
        entry = {"answers": int(inside.sum()), "hallucinated": int(labels[inside].sum())}
        for method in ("NLI", "LettuceDetect"):
            entry[method] = ranking(labels[inside], sources[inside], s[method][inside])
        result["terciles"][name] = entry
    base = oof_logistic(labels, sources, np.log1p(words)[:, None])
    result["log words only"] = ranking(labels, sources, base)
    for method in ("NLI", "LettuceDetect"):
        both = oof_logistic(labels, sources, np.column_stack([np.log1p(words), s[method]]))
        result[f"log words + {method}"] = {**ranking(labels, sources, both),
                                           "gain over words": difference(labels, sources, both, base)}
    return result


def calibration(rows) -> dict:
    labels, sources = labels_and_sources(rows)
    s = scores_of(rows)
    result = {"base rate": round(float(labels.mean()), 3)}
    for method in ("NLI", "LettuceDetect"):
        raw = np.clip(s[method], 0, 1)
        platt = oof_logistic(labels, sources, raw[:, None])
        result[method] = {"ECE raw": ece(labels, raw), "Brier raw": round(float(np.mean((raw - labels) ** 2)), 3),
                          "ECE Platt": ece(labels, platt),
                          "Brier Platt": round(float(np.mean((platt - labels) ** 2)), 3),
                          "mean raw score": round(float(raw.mean()), 3)}
    return result


def cost(rows) -> dict:
    result = {}
    for key in ("nli_seconds", "lettuce_seconds"):
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            result[key.replace("_seconds", "") + " median s"] = round(float(np.median(values)), 2)
    return result


def part_b(rows, types) -> dict:
    return {"type": by_type(rows, types), "model": by_model(rows), "length": length_control(rows),
            "calibration": calibration(rows), "cost": cost(rows)}
# endregion


# region Main
def main() -> None:
    import sys

    qa_only = "--qa-only" in sys.argv   # Part B on QA only, without looking at Study 2 while it runs
    types = span_types()
    qa = qa_rows()
    numbers = {"QA (Study 1 scores)": part_b(qa, types)}
    tasks = {}
    for task in () if qa_only else ("Summary", "Data2txt"):
        rows, failed = v2_rows(task)
        if not rows:
            continue
        tasks[task] = rows
        numbers[task] = {"Study 2": study2(task, rows), "failed rows": failed, **part_b(rows, types)}
    if len(tasks) == 2:
        numbers["H3 NLI Summary - Data2txt"] = unpaired(tasks["Summary"], tasks["Data2txt"], "NLI")
    path = OUT / "numbers_v2.json"
    path.write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    print(f"written {path}")


if __name__ == "__main__":
    main()
# endregion
