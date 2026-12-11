"""Figures for the second version of the paper (written to docs/paper/).

Usage:  python -m eval.paper_v2_figures
"""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval.paper_nli import EVAL_DIR, OUT  # noqa: E402
from eval.paper_report import labels_and_sources  # noqa: E402
from eval.paper_v2_report import oof_logistic, qa_rows, scores_of  # noqa: E402

DOCS = EVAL_DIR.parent / "docs" / "paper"
DETECTOR = "#2a6fdb"
TRAINED = "#0f9d76"
BASELINE = "#9aa3ad"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})


# region Helpers
def bars(ax, names, values, lows, highs, colors):
    y = np.arange(len(names))[::-1]
    ax.barh(y, values, color=colors, height=0.62)
    ax.errorbar(values, y, xerr=[np.array(values) - lows, np.array(highs) - values], fmt="none",
                ecolor="#333333", elinewidth=0.8, capsize=2)
    ax.set_yticks(y, names)
    ax.axvline(0.5, color="#555555", lw=0.7, ls="--")
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("AUROC (95% interval)")
    for yi, v, hi in zip(y, values, highs):
        ax.text(hi + 0.012, yi, f"{v:.3f}", va="center", fontsize=7)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(DOCS / name, dpi=300)
    plt.close(fig)
    print("written", name)
# endregion


# region Figures
def fig_qa(v1, v2):
    s = v1["systems test"]
    prior = v2["QA (Study 1 scores)"]["model"]["generator prior"]["model only"]
    rows = [("LettuceDetect*", s["LettuceDetect"], TRAINED), ("NLI, Short", s["NLI short"], DETECTOR),
            ("NLI, Naive", s["NLI naive"], DETECTOR), ("Words", s["words"], BASELINE),
            ("Generator prior", prior, BASELINE), ("Claims", s["claims"], BASELINE),
            ("Retrieval conf.", s["retrieval"], DETECTOR)]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    bars(ax, [r[0] for r in rows], [r[1]["auroc"] for r in rows], np.array([r[1]["ci"][0] for r in rows]),
         np.array([r[1]["ci"][1] for r in rows]), [r[2] for r in rows])
    save(fig, "fig_qa_auroc.png")


def fig_types(v2):
    types = v2["QA (Study 1 scores)"]["type"]
    kinds = [("Evident Conflict", "Evident\nconflict"), ("Evident Baseless Info", "Evident\nbaseless"),
             ("Subtle Baseless Info", "Subtle\nbaseless")]
    methods = [("NLI", DETECTOR), ("LettuceDetect", TRAINED), ("words", BASELINE)]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    x = np.arange(len(kinds))
    for i, (m, color) in enumerate(methods):
        vals = np.array([types[k][m]["auroc"] for k, _ in kinds])
        lo = np.array([types[k][m]["ci"][0] for k, _ in kinds])
        hi = np.array([types[k][m]["ci"][1] for k, _ in kinds])
        ax.bar(x + (i - 1) * 0.26, vals, 0.24, color=color, label="Words" if m == "words" else m,
               yerr=[vals - lo, hi - vals], ecolor="#333333", error_kw={"elinewidth": 0.7, "capsize": 1.5})
    ax.set_xticks(x, [f"{label}\n(n={types[k]['answers']})" for k, label in kinds])
    ax.axhline(0.5, color="#555555", lw=0.7, ls="--")
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("AUROC vs. correct answers")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig_types.png")


def fig_calibration():
    rows = qa_rows()
    labels, sources = labels_and_sources(rows)
    s = scores_of(rows)
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    edges = np.linspace(0, 1, 11)
    for ax, (name, color) in zip(axes, [("NLI", DETECTOR), ("LettuceDetect", TRAINED)]):
        raw = np.clip(s[name], 0, 1)
        platt = oof_logistic(labels, sources, raw[:, None])
        for probs, style, label in ((raw, "o-", "raw"), (platt, "s--", "Platt")):
            centres, rates = [], []
            for i in range(10):
                inside = (probs >= edges[i]) & ((probs < edges[i + 1]) if i < 9 else (probs <= 1))
                if inside.sum() >= 5:
                    centres.append(probs[inside].mean())
                    rates.append(labels[inside].mean())
            ax.plot(centres, rates, style, color=color, ms=3, lw=1, label=label,
                    alpha=1 if label == "raw" else 0.6)
        ax.plot([0, 1], [0, 1], color="#555555", lw=0.7, ls=":")
        ax.set_title(name, fontsize=8)
        ax.set_xlabel("predicted risk")
        ax.legend(frameon=False, fontsize=6.5)
    axes[0].set_ylabel("observed rate")
    save(fig, "fig_calibration.png")


def fig_tasks(v1, v2):
    tasks = [t for t in ("Summary", "Data2txt") if t in v2]
    if not tasks:
        print("Study 2 not available yet: fig_tasks skipped")
        return
    s = v1["systems test"]
    groups = [("QA", {"NLI": s["NLI short"], "LettuceDetect": s["LettuceDetect"], "words": s["words"]})]
    for t in tasks:
        st = v2[t]["Study 2"]
        groups.append((t, {"NLI": st["NLI"], "LettuceDetect": st["LettuceDetect"], "words": st["words"]}))
    methods = [("NLI", DETECTOR), ("LettuceDetect", TRAINED), ("words", BASELINE)]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    x = np.arange(len(groups))
    for i, (m, color) in enumerate(methods):
        vals = np.array([g[1][m]["auroc"] for g in groups])
        lo = np.array([g[1][m]["ci"][0] for g in groups])
        hi = np.array([g[1][m]["ci"][1] for g in groups])
        ax.bar(x + (i - 1) * 0.26, vals, 0.24, color=color, label="Words" if m == "words" else m,
               yerr=[vals - lo, hi - vals], ecolor="#333333", error_kw={"elinewidth": 0.7, "capsize": 1.5})
    ax.set_xticks(x, [g[0] for g in groups])
    ax.axhline(0.5, color="#555555", lw=0.7, ls="--")
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("AUROC")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    save(fig, "fig_tasks.png")
# endregion


def main() -> None:
    v1 = json.loads((OUT / "numbers.json").read_text(encoding="utf-8"))
    path = OUT / "numbers_v2.json"
    v2 = json.loads(path.read_text(encoding="utf-8"))
    fig_qa(v1, v2)
    fig_types(v2)
    fig_calibration()
    fig_tasks(v1, v2)


if __name__ == "__main__":
    main()
