"""Method 4 (optional): retrieval confidence.

If the search found nothing relevant, the model probably guessed.
This method never looks at the answer, so every sentence gets the same risk:

    risk = 1 - (relevance of the best passage)
"""

from app.detectors.common import CheckInput, MethodResult
from app.text import chunk_words


# region Method
def run(inp: CheckInput) -> MethodResult:
    scores = inp.relevance
    if scores is None:
        # Evaluation data has no scores yet, so calculate them now.
        from app.retrieve import relevance

        pieces = []
        for context in inp.contexts:
            pieces.extend(chunk_words(context, 150, 30))
        scores = relevance(inp.question, pieces)

    best = max(scores, default=0.0)
    risk = round(1 - best, 3)
    note = f"best passage relevance {best:.2f}"
    count = len(inp.sentences)
    return MethodResult("retrieval", [risk] * count, [note] * count, extra={"best_relevance": best})
# endregion
