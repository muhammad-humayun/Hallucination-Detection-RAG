"""Method 1: NLI claim checking.

An NLI model reads a premise (part of a passage) and a hypothesis (one sentence
of the answer). It says: entailment (proved), contradiction, or neutral.

    risk = 1 - (best entailment probability)
"""

from functools import lru_cache

from app.config import settings
from app.detectors.common import CheckInput, MethodResult
from app.text import sentence_windows


# region Model
@lru_cache(maxsize=1)   # load the model only once
def get_nli():
    """Return (model, position of "entailment", position of "contradiction")."""
    import torch
    from sentence_transformers import CrossEncoder

    from app.ingest import local_first

    # float32, because this model's default (float16) is very slow on a CPU.
    model = local_first(CrossEncoder, settings.nli_model, device="cpu", model_kwargs={"dtype": torch.float32})
    positions = {}
    for position, label in model.model.config.id2label.items():
        positions[label.lower()] = position
    return model, positions["entailment"], positions["contradiction"]


def entail_contra(pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
    """(entailment, contradiction) probability for each (premise, hypothesis) pair."""
    if not pairs:
        return []
    model, entail_position, contra_position = get_nli()
    all_probabilities = model.predict(pairs, apply_softmax=True, show_progress_bar=False)
    results = []
    for p in all_probabilities:
        results.append((float(p[entail_position]), float(p[contra_position])))
    return results
# endregion


# region Method
def judge_sentence(scores: list[tuple[float, float]]) -> tuple[float, str]:
    """scores: (entailment, contradiction) per window, most similar window first."""
    entail = max(e for e, c in scores)
    # Only the nearest windows may contradict. Unrelated text often seems to.
    nearest = scores[:settings.contradiction_windows]
    contra = max(c for e, c in nearest)

    if contra >= settings.contradiction_threshold and entail < 0.5:
        return max(1 - entail, contra), "contradicted"
    if entail >= 0.5:
        return 1 - entail, "supported"
    return 1 - entail, "unclear"


def run(inp: CheckInput) -> MethodResult:
    from app.ingest import get_embedder

    # Step 1: cut all passages into short windows.
    windows = []
    for context in inp.contexts:
        windows.extend(sentence_windows(context, settings.nli_window))
    if not windows or not inp.sentences:
        count = len(inp.sentences)
        return MethodResult("nli", [1.0] * count, ["no context"] * count)

    # Step 2: turn windows and sentences into vectors to see what is similar.
    embedder = get_embedder()
    window_vectors = embedder.encode(windows, normalize_embeddings=True, show_progress_bar=False)
    sentence_vectors = embedder.encode(inp.sentences, normalize_embeddings=True, show_progress_bar=False)

    # Step 3: pair every sentence with its most similar windows.
    pairs = []
    pairs_per_sentence = []
    for i, sentence in enumerate(inp.sentences):
        similarity = window_vectors @ sentence_vectors[i]
        most_similar = similarity.argsort()[::-1][:settings.nli_top_windows]
        for j in most_similar:
            pairs.append((windows[j], sentence))
        pairs_per_sentence.append(len(most_similar))

    # Step 4: run the model once on all pairs (faster), then read the results.
    all_scores = entail_contra(pairs)
    risks = []
    notes = []
    start = 0
    for count in pairs_per_sentence:
        risk, note = judge_sentence(all_scores[start:start + count])
        risks.append(round(risk, 3))
        notes.append(note)
        start += count
    return MethodResult("nli", risks, notes)
# endregion
