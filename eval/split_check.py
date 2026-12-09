"""How much do the results depend on the validation/test split?

eval/report.py uses one split. This script repeats the measurement on 61
different splits and prints the mean F1 and the middle 95%.

Usage:  python -m eval.split_check
"""

import numpy as np

from eval import report

SEEDS = [report.SEED] + list(range(100, 160))


# region Measure
def f1_on_split(val, test, val_scores, test_scores) -> float:
    threshold = report.best_threshold(report.labels_of(val), val_scores)
    return report.evaluate(report.labels_of(test), test_scores, threshold)["f1"]


def measure(rows) -> dict[str, list[float]]:
    """System name -> its F1 on every split."""
    results = {}
    for seed in SEEDS:
        report.SEED = seed
        val, test = report.split(rows)

        for method in report.PROFILES["all"]:
            f1 = f1_on_split(val, test, report.risks_of(val, method), report.risks_of(test, method))
            results.setdefault(method, []).append(f1)

        mixes = {"proposal formula": report.PROPOSAL,
                 "tuned quick": report.tune_weights(val, report.PROFILES["quick"]),
                 "tuned proposal 3": report.tune_weights(val, report.PROFILES["proposal"])}
        for name, weights in mixes.items():
            f1 = f1_on_split(val, test, report.combined(val, weights), report.combined(test, weights))
            results.setdefault(name, []).append(f1)

        # No skill at all: call every answer hallucinated.
        f1 = f1_on_split(val, test, [1] * len(val), [1] * len(test))
        results.setdefault("flag everything", []).append(f1)
    return results


def show(title: str, rows) -> None:
    print(f"\n{title} ({len(rows)} answers)")
    for name, values in measure(rows).items():
        low = np.percentile(values, 2.5)
        high = np.percentile(values, 97.5)
        print(f"  {name:<18} F1 {np.mean(values):.2f}  (95% range {low:.2f}-{high:.2f})")


def main() -> None:
    rows = []
    for row in report.load(report.score.settings.aggregate):
        if report.has_all_methods(row):
            rows.append(row)
    show("All data", rows)
    show("Only RAGTruth and HotpotQA", [r for r in rows if r["dataset"] in ("ragtruth", "hotpot")])


if __name__ == "__main__":
    main()
# endregion
