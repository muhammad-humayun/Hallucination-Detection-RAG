"""Extra method: LettuceDetect (not in the proposal, off by default).

A small model trained on RAGTruth. It marks the exact words of the answer that
the passages do not support. A sentence's risk is its strongest marked part.
"""

from functools import lru_cache

from app.config import settings
from app.detectors.common import CheckInput, MethodResult


# region Model
@lru_cache(maxsize=1)   # load the model only once
def get_lettuce():
    """Return the detector, or None if it cannot be loaded."""
    try:
        from lettucedetect.models.inference import HallucinationDetector

        return HallucinationDetector(method="transformer", model_path=settings.lettuce_model)
    except Exception as error:
        print(f"[lettuce] unavailable: {error}")
        return None
# endregion


# region Method
def find_spans(answer: str, found: list[dict]) -> list[tuple[int, int, float]]:
    """Keep confident marks and cut off spaces at their ends: (start, end, confidence)."""
    spans = []
    for item in found:
        confidence = float(item.get("confidence", 1.0))
        if confidence < settings.lettuce_threshold:
            continue
        text = answer[item["start"]:item["end"]]
        spaces_before = len(text) - len(text.lstrip())
        spaces_after = len(text) - len(text.rstrip())
        start = item["start"] + spaces_before
        end = item["end"] - spaces_after
        if end > start:
            spans.append((start, end, confidence))
    return spans


def run(inp: CheckInput) -> MethodResult | None:
    detector = get_lettuce()
    if detector is None:
        return None
    found = detector.predict(context=inp.contexts, question=inp.question,
                             answer=inp.answer, output_format="spans")
    spans = find_spans(inp.answer, found)

    risks = []
    notes = []
    for start, end in inp.spans:
        text_end = start + len(inp.answer[start:end].rstrip())
        highest = 0.0
        for span_start, span_end, confidence in spans:
            overlaps = span_start < text_end and span_end > start
            if overlaps:
                highest = max(highest, confidence)
        risks.append(round(highest, 3))
        notes.append("flagged span" if highest > 0 else "ok")

    positions = [(start, end) for start, end, confidence in spans]
    return MethodResult("lettuce", risks, notes, extra={"spans": positions})
# endregion
