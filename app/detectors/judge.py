"""Method 3: LLM-as-judge.

A second Llama prompt acts as a strict fact-checker. It gets the passages and
the answer's sentences as a numbered list and must say, for each one, whether
the passages fully support it. Risk is 0 (supported) or 1 (not supported) per
sentence; 0.5 if the model's reply cannot be read."""

import json
import re

from app import generate as gen
from app.detectors.common import CheckInput, MethodResult

JUDGE_SYSTEM = """You are a strict fact-checker. You are given CONTEXT and numbered STATEMENTS.
For each statement decide: is every fact in it stated in the CONTEXT?
- "yes" only if the CONTEXT clearly states it.
- "no" if any part is missing from the CONTEXT, contradicts it, or needs outside knowledge.
Reply with JSON only, in this form: {"verdicts": ["yes", "no"]}
Give exactly one verdict per statement, in order."""


# region Method
YES_WORDS = ("yes", "true", "supported")
NO_WORDS = ("no", "false", "unsupported", "not supported")


def verdict_to_risk(verdict) -> float:
    """"yes" -> 0, "no" -> 1, anything else -> 0.5 (we do not know)."""
    if isinstance(verdict, dict):
        verdict = next(iter(verdict.values()), "")
    word = str(verdict).strip().lower()
    if word in YES_WORDS:
        return 0.0
    if word in NO_WORDS:
        return 1.0
    return 0.5


def read_verdicts(reply: str) -> list:
    """Read the verdict list out of the judge's reply."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        # Not JSON: just look for the words themselves.
        return re.findall(r"\b(yes|no|true|false)\b", reply.lower())

    if isinstance(data, dict):
        data = data.get("verdicts", data)
    if isinstance(data, dict):
        return list(data.values())
    if isinstance(data, list):
        return data
    return []


def parse_verdicts(reply: str, n: int) -> list[float]:
    """One risk for each of the n statements. Missing verdicts count as 0.5."""
    risks = []
    for verdict in read_verdicts(reply)[:n]:
        risks.append(verdict_to_risk(verdict))
    while len(risks) < n:
        risks.append(0.5)
    return risks


def run(inp: CheckInput) -> MethodResult:
    lines = []
    for number, sentence in enumerate(inp.sentences, start=1):
        lines.append(f"{number}. {sentence}")
    statements = "\n".join(lines)

    user = f"CONTEXT:\n{gen.format_passages(inp.contexts)}\n\nSTATEMENTS:\n{statements}"
    reply = gen.chat(JUDGE_SYSTEM, user, json_mode=True)
    risks = parse_verdicts(reply, len(inp.sentences))

    names = {0.0: "supported", 1.0: "not supported", 0.5: "unreadable verdict"}
    notes = [names[risk] for risk in risks]
    return MethodResult("judge", risks, notes, extra={"reply": reply})
# endregion
