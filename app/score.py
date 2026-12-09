"""Turn the results of all methods into ONE score and ONE label.

Step 1 (aggregate): many sentence risks -> one risk for the whole answer
Step 2 (combine):   many method risks   -> one final score
Step 3 (label_for): the final score     -> Safe, Check or Risky
"""

import json

from app.config import WEIGHTS_FILE, settings

# region Defaults
# The proposal formula: score = 0.5*nli + 0.3*consistency + 0.2*judge.
# Retrieval confidence and LettuceDetect count only after tuning.
DEFAULT_WEIGHTS = {"nli": 0.5, "consistency": 0.3, "judge": 0.2, "retrieval": 0.0, "lettuce": 0.0}
DEFAULT_THRESHOLDS = {"check": 0.35, "risky": 0.60}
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
# endregion


# region Tuned weights
def load_profile(methods: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """Return (weights, thresholds). Tuned values are used if the file exists."""
    try:
        content = WEIGHTS_FILE.read_text(encoding="utf-8")
        profiles = json.loads(content)["profiles"]
    except (OSError, KeyError, json.JSONDecodeError):
        return DEFAULT_WEIGHTS, DEFAULT_THRESHOLDS

    name = ",".join(sorted(methods))
    profile = profiles.get(name)
    if not profile:
        profile = profiles.get("all")
    if not profile:
        return DEFAULT_WEIGHTS, DEFAULT_THRESHOLDS
    return profile["weights"], profile["thresholds"]
# endregion
