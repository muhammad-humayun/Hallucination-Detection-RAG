"""Check an answer against its passages: run the detection methods, mix their
results into one hallucination score (0..1) and a label (Safe / Check / Risky)."""

import time
from dataclasses import dataclass, field

from app import detectors, score
from app.config import settings
from app.generate import is_abstention, is_overview
from app.text import make_claims, split_sentences, strip_citations


# region Result types
@dataclass
class SentenceCheck:
    text: str
    start: int                      # character offsets in the answer
    end: int
    risk: float                     # combined risk of this sentence, 0..1
    level: str                      # Safe | Check | Risky
    method_risks: dict[str, float] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def supported(self) -> bool:
        return self.level != "Risky"


@dataclass
class Verification:
    label: str                      # Safe | Check | Risky | Abstained
    risk: float                     # combined hallucination score, 0..1
    sentences: list[SentenceCheck] = field(default_factory=list)
    method_risks: dict[str, float] = field(default_factory=dict)    # per method, answer level
    method_seconds: dict[str, float] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0
    skipped: list[str] = field(default_factory=list)   # methods not run because their weight is 0
# endregion


# region Verify
def make_input(question: str, answer: str, sentences: list, contexts: list[str],
               relevance: list[float] | None) -> detectors.CheckInput:
    """Collect everything a detection method needs."""
    positions = []
    texts = []
    for start, end, text, claim in sentences:
        positions.append((start, end))
        texts.append(claim)
    return detectors.CheckInput(question=question, answer=answer, spans=positions,
                                sentences=texts, contexts=contexts, relevance=relevance)


def check_sentences(sentences: list, results: dict, weights: dict, thresholds: dict) -> list[SentenceCheck]:
    """Give every sentence its own score and label."""
    checks = []
    for i, (start, end, text, claim) in enumerate(sentences):
        method_risks = {}
        notes = {}
        for name, result in results.items():
            method_risks[name] = result.sentence_risks[i]
            if i < len(result.notes):
                notes[name] = result.notes[i]
        risk = round(score.combine(method_risks, weights), 3)
        level = score.final_label(risk, thresholds, method_risks)
        checks.append(SentenceCheck(text=text, start=start, end=end, risk=risk, level=level,
                                    method_risks=method_risks, notes=notes))
    return checks


def verify_texts(question: str, answer: str, contexts: list[str], methods: list[str] | None = None,
                 relevance: list[float] | None = None, overview: bool = False) -> Verification:
    """Check an answer against plain passage texts."""
    started = time.perf_counter()

    # "I don't know" makes no claim, so there is nothing to check.
    # region Summaries may say what a document does not cover
    # A summary such as "It does not provide salary details" is not a refusal,
    # so for summaries only a plain "I don't know" counts.
    if overview:
        refused = strip_citations(answer).strip().lower().startswith(("i don't know", "i do not know"))
    else:
        refused = is_abstention(answer)
    if refused:
        return Verification(label="Abstained", risk=0.0)
    # endregion
    sentences = make_claims(split_sentences(answer))
    if not sentences or not contexts:
        return Verification(label="Risky", risk=1.0)

    # Step 1: run the detection methods.
    if not methods:
        methods = settings.method_list()
    # region Skip methods whose weight is 0 (faster, same score)
    # The weights are chosen for the methods that were asked for. A method with
    # weight 0 cannot change the score, so running it only costs time (the tuned
    # weights give self-consistency 0, and it takes most of the checking time).
    weights, thresholds = score.load_profile(methods)
    # Info-only methods (the judge) still run so the user can see them.
    info = set(settings.info_methods.split(","))
    skipped = [m for m in methods if weights.get(m, 0.0) <= 0 and m not in info]
    to_run = [m for m in methods if m not in skipped] or methods
    if to_run is methods:
        skipped = []
    # endregion
    inp = make_input(question, answer, sentences, contexts, relevance)
    results = detectors.run_methods(inp, to_run)
    if not results:
        # Every method failed, so we must not call the answer safe.
        return Verification(label="Risky", risk=1.0)

    # Step 2: one risk per method, then one final score and label.
    method_risks = {}
    method_seconds = {}
    for name, result in results.items():
        method_risks[name] = round(score.aggregate(result.sentence_risks), 3)
        method_seconds[name] = result.seconds
    final_score = round(score.combine(method_risks, weights), 3)

    # Step 3: the weights that were really used (they add up to 1).
    weight_total = sum(weights.get(name, 0.0) for name in results)
    if weight_total == 0:
        weight_total = 1.0
    used_weights = {}
    for name in results:
        used_weights[name] = round(weights.get(name, 0.0) / weight_total, 3)

    return Verification(
        label=score.final_label(final_score, thresholds, method_risks),
        risk=final_score,
        sentences=check_sentences(sentences, results, weights, thresholds),
        method_risks=method_risks,
        method_seconds=method_seconds,
        weights=used_weights,
        thresholds=thresholds,
        seconds=round(time.perf_counter() - started, 2),
        skipped=skipped,
    )


def verify(question: str, answer: str, passages: list, methods: list[str] | None = None) -> Verification:
    """Check an answer against Passage objects."""
    texts = [p.text for p in passages]
    relevance = [p.relevance for p in passages]
    return verify_texts(question, answer, texts, methods, relevance=relevance,
                        overview=is_overview(passages))
# endregion
