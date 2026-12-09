"""Turn the raw detector results into numbers, tuned weights and charts.

Reads   eval/results/scores.jsonl
Writes  eval/results/metrics.json, REPORT.md, *.png   and   data/weights.json

Steps:
  1. One risk per method per answer (aggregate the sentence risks).
  2. Split the examples in two halves: VALIDATION (to tune) and TEST (to report).
  3. For every method: pick the threshold with the best F1 on validation, then
     measure precision / recall / F1 / AUROC on test.
  4. Combined score: try every weight mix in steps of 0.1 on validation, keep the
     best, measure on test. Also report the proposal's fixed 0.5/0.3/0.2 formula.
  5. Save the tuned weights and thresholds for the app.

Usage:  python -m eval.report
"""

import itertools
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve

from app import generate as gen
from app import score
from app.config import WEIGHTS_FILE
from app.detectors import TITLES
from app.text import strip_citations
from eval import errors

RESULTS = Path(__file__).resolve().parent / "results"
SCORES = RESULTS / "scores.jsonl"
SEED = 7
# Examples inspected while developing the methods (the self-consistency formula
# was changed after looking at them), so they may only be used for tuning.
DEBUGGED = {"own-0", "own-5", "own-planted-0", "own-planted-8", "own-planted-20",
            "truthfulqa-0-true", "truthfulqa-0-false", "ragtruth-15131"}
PROPOSAL = {"nli": 0.5, "consistency": 0.3, "judge": 0.2}
PROFILES = {
    "all": ["nli", "lettuce", "retrieval", "consistency", "judge"],
    "app": ["nli", "retrieval", "consistency", "judge"],   # the app's full check
    "quick": ["nli", "retrieval"],                         # the app's quick check
    "proposal": ["nli", "consistency", "judge"],
}


# region Data
def load_examples() -> dict:
    """All test-set examples: id -> example."""
    examples = {}
    for path in (RESULTS.parent / "data").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                example = json.loads(line)
                examples[example["id"]] = example
    return examples


def load(aggregate: str) -> list[dict]:
    """The saved scores. Labels come from the test sets, so a label can be
    corrected without running the slow detectors again."""
    examples = load_examples()
    rows = []
    for line in SCORES.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        example = examples.get(row["id"])
        if example is None or not row["methods"]:
            continue
        # "I don't know" answers have nothing to check.
        if gen.is_abstention(strip_citations(example["answer"])):
            continue
        row["label"] = example["label"]
        row["risk"] = {}
        row["secs"] = {}
        for method, result in row["methods"].items():
            row["risk"][method] = score.aggregate(result["sentence_risks"], aggregate)
            row["secs"][method] = result["seconds"]
        rows.append(row)
    return rows


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Half validation, half test, keeping each dataset and label balanced."""
    rng = random.Random(SEED)
    val = []
    test = []
    groups = {}   # (dataset, label) -> its rows
    for row in rows:
        if row["id"] in DEBUGGED:
            val.append(row)   # looked at while fixing the methods: never test on these
            continue
        key = (row["dataset"], row["label"])
        groups.setdefault(key, []).append(row)

    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        half = (len(group) + 1) // 2
        val.extend(group[:half])
        test.extend(group[half:])
    return val, test
# endregion


# region Metrics
def auroc(labels, scores) -> float | None:
    """How well the scores rank hallucinations above good answers (1 = perfect)."""
    if len(set(labels)) < 2:
        return None   # needs both kinds of answers
    return float(roc_auc_score(labels, scores))


def f1_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """F1 when every score from the threshold up counts as 'hallucinated'."""
    flagged = scores >= threshold
    real = labels == 1
    caught = int((flagged & real).sum())
    if caught == 0:
        return 0.0
    return 2 * caught / (int(flagged.sum()) + int(real.sum()))


def best_threshold(labels, scores) -> float:
    """Threshold with the highest F1 (ties: the lower threshold, to favour recall)."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    best = 0.5
    best_f1 = -1.0
    for threshold in np.unique(np.round(scores, 3)):
        f1 = f1_at(labels, scores, threshold)
        if f1 > best_f1:
            best = float(threshold)
            best_f1 = f1
    return best


def evaluate(labels, scores, threshold) -> dict:
    """Precision, recall, F1 and AUROC at one threshold."""
    flagged = [s >= threshold for s in scores]
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, flagged, average="binary", zero_division=0)
    ranking = auroc(labels, scores)
    return {
        "precision": round(float(precision), 3),
        "recall": round(float(recall), 3),
        "f1": round(float(f1), 3),
        "auroc": None if ranking is None else round(ranking, 3),
        "threshold": round(threshold, 3),
        "n": len(labels),
        "hallucinated": int(sum(labels)),
    }


def interval(values) -> list[float]:
    """The middle 95% of the values."""
    low = round(float(np.percentile(values, 2.5)), 2)
    high = round(float(np.percentile(values, 97.5)), 2)
    return [low, high]


def bootstrap_ci(labels, scores, threshold, n=1000) -> dict:
    """95% confidence interval for F1 and AUROC.

    Draw a new test set of the same size 1000 times (an answer may be drawn
    more than once), measure each time, and keep the middle 95%.
    """
    rng = np.random.default_rng(SEED)
    labels = np.array(labels)
    scores = np.array(scores)
    f1s = []
    aurocs = []
    for _ in range(n):
        drawn = rng.integers(0, len(labels), len(labels))
        if len(set(labels[drawn])) < 2:
            continue
        result = precision_recall_fscore_support(
            labels[drawn], scores[drawn] >= threshold, average="binary", zero_division=0)
        f1s.append(result[2])
        aurocs.append(roc_auc_score(labels[drawn], scores[drawn]))
    return {"f1": interval(f1s), "auroc": interval(aurocs)}


def combined(rows, weights) -> list[float]:
    """The combined score of every answer."""
    scores = []
    for row in rows:
        risks = {}
        for method in weights:
            if method in row["risk"]:
                risks[method] = row["risk"][method]
        scores.append(score.combine(risks, weights))
    return scores


def tune_weights(val, methods) -> dict[str, float]:
    """Try every mix of weights in steps of 0.1 that adds up to 1. Keep the best."""
    labels = np.array([row["label"] for row in val])
    risks = np.array([[row["risk"][m] for m in methods] for row in val])   # answers x methods

    best_weights = None
    best_quality = (-1.0, -1.0)
    for tenths in itertools.product(range(11), repeat=len(methods)):
        if sum(tenths) != 10:
            continue
        weights = np.array(tenths) / 10
        scores = risks @ weights
        ranking = round(float(roc_auc_score(labels, scores)), 4)
        f1 = f1_at(labels, scores, best_threshold(labels, scores))
        quality = (ranking, f1)   # first AUROC, then F1 if AUROC is equal
        if quality > best_quality:
            best_quality = quality
            best_weights = {}
            for method, weight in zip(methods, weights):
                best_weights[method] = float(weight)
    return best_weights


def check_threshold(labels, scores, risky: float) -> float:
    """Below this the answer is 'Safe': the highest cut that still catches 90% of
    the hallucinations on validation, kept clearly below the Risky cut."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    real = labels == 1
    best = risky * 0.5
    for threshold in np.unique(np.round(scores, 3)):
        caught = ((scores >= threshold) & real).sum()
        recall = caught / max(real.sum(), 1)
        if recall >= 0.9 and threshold < risky:
            best = float(threshold)
    return round(min(best, risky * 0.9), 3)
# endregion


# region Charts
def save_chart(figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(RESULTS / name, dpi=140)
    figure.clear()


def roc_chart(plt, rows, scores) -> None:
    labels = labels_of(rows)
    figure, ax = plt.subplots(figsize=(6, 5))
    for method in PROFILES["all"]:
        risks = risks_of(rows, method)
        false_alarms, caught, _ = roc_curve(labels, risks)
        ax.plot(false_alarms, caught, label=f"{TITLES[method]} ({auroc(labels, risks):.2f})")
    false_alarms, caught, _ = roc_curve(labels, scores)
    ax.plot(false_alarms, caught, "k-", linewidth=2.5, label=f"Combined ({auroc(labels, scores):.2f})")
    ax.plot([0, 1], [0, 1], ":", color="grey")   # what guessing would give
    ax.set(xlabel="False alarm rate", ylabel="Hallucinations caught", title="ROC curves (all examples)")
    ax.legend(fontsize=8, loc="lower right")
    save_chart(figure, "roc.png")


def quality_chart(plt, table) -> None:
    names = list(table)
    x = np.arange(len(names))
    figure, ax = plt.subplots(figsize=(7, 4))
    for i, metric in enumerate(("precision", "recall", "f1")):
        values = [table[name][metric] for name in names]
        ax.bar(x + (i - 1) * 0.27, values, 0.27, label=metric.capitalize())
    ax.axhline(0.75, linestyle="--", color="grey", linewidth=1)
    ax.text(len(names) - 0.5, 0.76, "target F1 0.75", fontsize=8, ha="right", color="grey")
    ax.set_xticks(x, names, rotation=25, ha="right", fontsize=8)
    ax.set(ylim=(0, 1.05), title="Detector quality on the test half")
    ax.legend(fontsize=8)
    save_chart(figure, "f1.png")


def time_chart(plt, rows) -> None:
    titles = []
    seconds = []
    for method in PROFILES["all"]:
        titles.append(TITLES[method])
        seconds.append(float(np.mean([row["secs"][method] for row in rows])))
    figure, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(titles, seconds, color="#4878a8")
    for i, value in enumerate(seconds):
        ax.text(value, i, f" {value:.1f}s", va="center", fontsize=8)
    ax.set(xlabel="Seconds per answer (CPU)", title="Cost of each method")
    save_chart(figure, "time.png")


def distribution_chart(plt, rows, scores) -> None:
    supported = []
    hallucinated = []
    for row, value in zip(rows, scores):
        if row["label"] == 1:
            hallucinated.append(value)
        else:
            supported.append(value)
    figure, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(supported, bins=15, range=(0, 1), alpha=0.7, label="Supported", color="#2e8b57")
    ax.hist(hallucinated, bins=15, range=(0, 1), alpha=0.7, label="Hallucinated", color="#c0392b")
    ax.set(xlabel="Combined hallucination score", ylabel="Answers", title="Score distribution")
    ax.legend(fontsize=8)
    save_chart(figure, "distribution.png")


def charts(rows, table, weights) -> None:
    import matplotlib
    matplotlib.use("Agg")   # draw to files, no window
    import matplotlib.pyplot as plt

    scores = combined(rows, weights)
    roc_chart(plt, rows, scores)
    quality_chart(plt, table)
    time_chart(plt, rows)
    distribution_chart(plt, rows, scores)
    plt.close("all")
# endregion


# region Main
PROFILE_TITLES = {
    "all": "Combined, all 5 (tuned)",
    "app": "Combined, proposal 4 (tuned)",
    "quick": "Combined, quick 2 (tuned)",
    "proposal": "Combined, proposal 3 (tuned)",
}
PROPOSAL_TITLE = "Proposal formula (0.5/0.3/0.2)"


def labels_of(rows) -> list[int]:
    return [row["label"] for row in rows]


def risks_of(rows, method) -> list[float]:
    return [row["risk"][method] for row in rows]


def has_all_methods(row) -> bool:
    return all(method in row["risk"] for method in PROFILES["all"])


def rounded_auroc(labels, scores):
    value = auroc(labels, scores)
    return None if value is None else round(value, 2)


def compare_aggregates() -> dict:
    """AUROC of each method with "max", "mean" and "blend"."""
    result = {}
    for mode in ("max", "mean", "blend"):
        rows = [row for row in load(mode) if has_all_methods(row)]
        labels = labels_of(rows)
        result[mode] = {}
        for method in PROFILES["all"]:
            result[mode][method] = round(auroc(labels, risks_of(rows, method)) or 0, 3)
    return result


def auroc_by_dataset(rows, weights) -> dict:
    result = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        part = [row for row in rows if row["dataset"] == dataset]
        labels = labels_of(part)
        line = {"n": len(part), "hallucinated": int(sum(labels))}
        for method in PROFILES["all"]:
            line[TITLES[method]] = rounded_auroc(labels, risks_of(part, method))
        line["Combined"] = rounded_auroc(labels, combined(part, weights))
        result[dataset] = line
    return result


def mean_faithfulness(rows):
    """Share of sentences the judge finds supported (the RAGAS idea)."""
    values = []
    for row in rows:
        risks = row["methods"]["judge"]["sentence_risks"]
        values.append(1 - float(np.mean(risks)))
    if not values:
        return None
    return round(float(np.mean(values)), 2)


def faithfulness_by_dataset(rows) -> dict:
    result = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        supported = [r for r in rows if r["dataset"] == dataset and not r["label"]]
        hallucinated = [r for r in rows if r["dataset"] == dataset and r["label"]]
        result[dataset] = {"supported answers": mean_faithfulness(supported),
                           "hallucinated answers": mean_faithfulness(hallucinated)}
    return result


def mean_seconds(rows) -> dict:
    result = {}
    for method in PROFILES["all"]:
        seconds = [row["secs"][method] for row in rows]
        result[TITLES[method]] = round(float(np.mean(seconds)), 1)
    return result


def main() -> None:
    # Step 1: load the scores and split them.
    rows = [row for row in load(score.settings.aggregate) if has_all_methods(row)]
    val, test = split(rows)
    val_labels = labels_of(val)
    test_labels = labels_of(test)
    print(f"{len(rows)} scored answers: {len(val)} validation, {len(test)} test")

    table = {}      # quality of every system on the test half
    systems = {}    # test scores and thresholds, for the error list

    # Step 2: every method alone.
    for method in PROFILES["all"]:
        threshold = best_threshold(val_labels, risks_of(val, method))
        scores = risks_of(test, method)
        table[TITLES[method]] = evaluate(test_labels, scores, threshold)
        systems[TITLES[method]] = {"scores": scores, "threshold": threshold}

    # Step 3: the fixed proposal formula.
    threshold = best_threshold(val_labels, combined(val, PROPOSAL))
    scores = combined(test, PROPOSAL)
    table[PROPOSAL_TITLE] = evaluate(test_labels, scores, threshold)
    systems[PROPOSAL_TITLE] = {"scores": scores, "threshold": threshold}

    # Step 4: tuned mixes.
    profiles = {}
    tuned = {}
    for name, methods in PROFILES.items():
        weights = tune_weights(val, methods)
        val_scores = combined(val, weights)
        scores = combined(test, weights)
        risky = best_threshold(val_labels, val_scores)
        title = PROFILE_TITLES[name]

        table[title] = evaluate(test_labels, scores, risky)
        table[title]["weights"] = weights
        table[title]["ci"] = bootstrap_ci(test_labels, scores, risky)
        systems[title] = {"scores": scores, "threshold": risky}
        tuned[name] = weights

        key = "all" if name == "all" else ",".join(sorted(methods))
        check = check_threshold(val_labels, val_scores, risky)
        profiles[key] = {"weights": weights, "thresholds": {"check": check, "risky": round(risky, 3)}}

    # Step 5: save everything.
    metrics = {
        "n_scored": len(rows), "n_validation": len(val), "n_test": len(test),
        "aggregate": score.settings.aggregate,
        "aggregate_comparison_auroc": compare_aggregates(),
        "test_table": table,
        "auroc_by_dataset": auroc_by_dataset(rows, tuned["all"]),
        "seconds_per_answer": mean_seconds(rows),
        "faithfulness": faithfulness_by_dataset(rows),
        "profiles": profiles,
    }
    extra = RESULTS / "pipeline_comparison.json"
    if extra.exists():
        metrics["pipeline_comparison"] = json.loads(extra.read_text(encoding="utf-8"))
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    WEIGHTS_FILE.write_text(json.dumps({"profiles": profiles}, indent=2), encoding="utf-8")
    errors.save_rows(errors.build_rows(test, load_examples(), systems), RESULTS / "errors.json")
    charts(rows, table, tuned["all"])
    write_report(metrics)
    print(json.dumps(table, indent=1))


def md_row(cells) -> str:
    """One line of a markdown table."""
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def dash(value, form: str = "") -> str:
    """The value as text, or "-" when there is none."""
    return "-" if value is None else format(value, form)


def write_report(m: dict) -> None:
    lines = [
        "# Evaluation results", "",
        f"{m['n_scored']} answers scored ({m['n_validation']} to tune, {m['n_test']} to test). "
        "Abstentions (\"I don't know\") are left out because there is nothing to check.", "",
        "## Detector quality on the test half", "",
        md_row(["Method", "Precision", "Recall", "F1", "AUROC", "Threshold"]),
        "|---|---|---|---|---|---|",
    ]
    for name, r in m["test_table"].items():
        lines.append(md_row([name, f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1']:.2f}",
                             dash(r["auroc"], ".2f"), f"{r['threshold']:.2f}"]))

    lines += ["", "Tuned weights:", ""]
    for name, r in m["test_table"].items():
        if "weights" not in r:
            continue
        used = []
        for method, weight in r["weights"].items():
            if weight > 0:
                used.append(f"{method} {weight:.1f}")
        f1_low, f1_high = r["ci"]["f1"]
        auroc_low, auroc_high = r["ci"]["auroc"]
        lines.append(f"- **{name}:** {', '.join(used)}. 95% interval: F1 {f1_low}-{f1_high}, "
                     f"AUROC {auroc_low}-{auroc_high}.")

    lines += ["", "## AUROC by dataset (all examples)", ""]
    first_dataset = next(iter(m["auroc_by_dataset"].values()))
    columns = list(first_dataset)
    lines.append(md_row(["Dataset"] + columns))
    lines.append("|---|" + "---|" * len(columns))
    for dataset, r in m["auroc_by_dataset"].items():
        lines.append(md_row([dataset] + [dash(r[column]) for column in columns]))

    lines += ["", "## Faithfulness (RAGAS definition, judged by Llama 3.2)", "",
              "Share of an answer's sentences that the judge finds supported by the context. "
              "Computed with our own judge prompt, not with the `ragas` library.", "",
              md_row(["Dataset", "Supported answers", "Hallucinated answers"]), "|---|---|---|"]
    for dataset, r in m["faithfulness"].items():
        lines.append(md_row([dataset, r["supported answers"], r["hallucinated answers"]]))

    lines += ["", "## Seconds per answer (CPU)", "", md_row(["Method", "Seconds"]), "|---|---|"]
    for method, seconds in m["seconds_per_answer"].items():
        lines.append(md_row([method, seconds]))

    if "pipeline_comparison" in m:
        lines += ["", "## Plain RAG vs self-checking RAG (own question set)", "",
                  md_row(["Pipeline", "Correct", "Hallucinated", "Abstained", "Seconds per answer"]),
                  "|---|---|---|---|---|"]
        for name, r in m["pipeline_comparison"]["pipelines"].items():
            lines.append(md_row([name, r["correct"], r["hallucinated"], r["abstained"], r["seconds"]]))

    lines += ["", "Charts: `roc.png`, `f1.png`, `time.png`, `distribution.png`.", ""]
    (RESULTS / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
# endregion
