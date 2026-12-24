"""Turn the results of all methods into ONE score and ONE label.

Step 1 (aggregate): many sentence risks -> one risk for the whole answer
Step 2 (combine):   many method risks   -> one final score
Step 3 (label_for): the final score     -> Safe, Check or Risky
"""

import json

from app.config import WEIGHTS_FILE, settings

# region Defaults
# The rule from our paper (875 RAGTruth QA answers, weights chosen on held-out
# question folds): score = 0.9*LettuceDetect + 0.1*NLI, AUROC 0.854.
# Retrieval, self-consistency and the judge get no weight.
# Risky from 0.89: the best-F1 cut-off (precision 0.75, recall 0.63), chosen by
# 3 of the 5 folds. Check from 0.45: LettuceDetect marked a span (recall 0.71).
DEFAULT_WEIGHTS = {"lettuce": 0.9, "nli": 0.1, "retrieval": 0.0, "consistency": 0.0, "judge": 0.0}
DEFAULT_THRESHOLDS = {"check": 0.45, "risky": 0.89}
# endregion


# region Scoring steps
def aggregate(risks: list[float], mode: str | None = None) -> float:
    """Step 1: one risk for the answer. Default "max": one bad sentence is enough."""
    if not risks:
        return 0.0
    if not mode:
        mode = settings.aggregate

    highest = max(risks)
    average = sum(risks) / len(risks)
    if mode == "mean":
        return average
    if mode == "blend":
        return 0.5 * highest + 0.5 * average
    return highest


def combine(method_risks: dict[str, float], weights: dict[str, float]) -> float:
    """Step 2: weighted average of the methods that really ran."""
    if not method_risks:
        return 0.0

    weighted_sum = 0.0
    weight_total = 0.0
    for method, risk in method_risks.items():
        weight = weights.get(method, 0.0)
        weighted_sum += risk * weight
        weight_total += weight

    # No method has a weight: use the plain average.
    if weight_total <= 0:
        return sum(method_risks.values()) / len(method_risks)
    return weighted_sum / weight_total


def label_for(risk: float, thresholds: dict[str, float]) -> str:
    """Step 3: turn the score into a label."""
    if risk >= thresholds["risky"]:
        return "Risky"
    if risk >= thresholds["check"]:
        return "Check"
    return "Safe"


def nli_objects(method_risks: dict[str, float]) -> bool:
    """True if LettuceDetect ran but NLI is almost certain of an error."""
    return "lettuce" in method_risks and method_risks.get("nli", 0.0) >= settings.nli_alarm


def final_label(risk: float, thresholds: dict[str, float], method_risks: dict[str, float]) -> str:
    """The label, with the safety net: never Safe when NLI strongly objects."""
    label = label_for(risk, thresholds)
    return "Check" if label == "Safe" and nli_objects(method_risks) else label
# endregion


# region Tuned weights
def load_profile(methods: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """Return (weights, thresholds). Method sets with LettuceDetect use the
    paper's rule; others use the tuned file if it has them."""
    if "lettuce" in methods:
        return DEFAULT_WEIGHTS, DEFAULT_THRESHOLDS
    try:
        content = WEIGHTS_FILE.read_text(encoding="utf-8")
        profiles = json.loads(content)["profiles"]
    except (OSError, KeyError, json.JSONDecodeError):
        return DEFAULT_WEIGHTS, DEFAULT_THRESHOLDS

    name = ",".join(sorted(methods))
    profile = profiles.get(name) or profiles.get("all")
    if not profile:
        return DEFAULT_WEIGHTS, DEFAULT_THRESHOLDS
    return profile["weights"], profile["thresholds"]
# endregion
