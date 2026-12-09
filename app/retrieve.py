"""Find the best passages for a question.

Step 1: vector search finds passages with a similar MEANING.
Step 2: BM25 search finds passages with the same WORDS.
Step 3: both lists are merged (reciprocal rank fusion).
Step 4: a re-ranker reads question + passage together and picks the best ones.
"""

from dataclasses import dataclass
from functools import lru_cache

from app.config import settings
from app.ingest import get_collection, get_embedder, local_first
from app.text import tokenize

# The bge embedding model works best when the question starts with this text.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# region Passage
@dataclass
class Passage:
    text: str
    source: str               # file name
    page: int
    score: float              # similarity to the question (1.0 = same meaning)
    relevance: float = 0.0    # re-ranker score, 0 to 1
    found_by: str = "vector"  # vector, bm25 or both
# endregion


# region Re-ranker
@lru_cache(maxsize=1)   # load the model only once
def get_reranker():
    from sentence_transformers import CrossEncoder

    return local_first(CrossEncoder, settings.rerank_model, device="cpu")


def relevance(question: str, texts: list[str]) -> list[float]:
    """How well does each text answer the question? 0 = not at all, 1 = very well."""
    import torch

    if not texts:
        return []
    pairs = []
    for text in texts:
        pairs.append((question, text))
    raw_scores = get_reranker().predict(pairs, activation_fn=torch.nn.Identity(), show_progress_bar=False)
    # Sigmoid squeezes any number into the range 0 to 1.
    return torch.sigmoid(torch.as_tensor(raw_scores, dtype=torch.float32)).tolist()
# endregion


# region BM25 keyword search
_bm25_cache: dict = {}


def bm25_index(collection):
    """Build the keyword index. It is rebuilt only when the chunks change."""
    from rank_bm25 import BM25Okapi

    key = (str(collection.id), collection.count())
    if _bm25_cache.get("key") != key:
        data = collection.get(include=["documents"])
        tokenized_chunks = []
        for document in data["documents"]:
            tokenized_chunks.append(tokenize(document) or ["_"])
        _bm25_cache["key"] = key
        _bm25_cache["ids"] = data["ids"]
        _bm25_cache["index"] = BM25Okapi(tokenized_chunks)
    return _bm25_cache["ids"], _bm25_cache["index"]


def bm25_search(collection, question: str, n: int) -> list[str]:
    """Ids of the best keyword matches, best first."""
    ids, index = bm25_index(collection)
    scores = index.get_scores(tokenize(question))

    positions = list(range(len(ids)))
    positions.sort(key=lambda i: scores[i], reverse=True)

    best_ids = []
    for i in positions[:n]:
        if scores[i] > 0:
            best_ids.append(ids[i])
    return best_ids
# endregion


# region Merging the two lists
def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Merge ranked lists. Each list gives a passage 1 / (k + rank) points,
    so a passage found by both searches comes first."""
    points: dict[str, float] = {}
    for ranking in rankings:
        rank = 1
        for doc_id in ranking:
            points[doc_id] = points.get(doc_id, 0.0) + 1.0 / (k + rank)
            rank += 1
    return sorted(points, key=lambda doc_id: points[doc_id], reverse=True)


def who_found_it(doc_id: str, vector_ids: list[str], keyword_ids: list[str]) -> str:
    if doc_id in vector_ids and doc_id in keyword_ids:
        return "both"
    if doc_id in vector_ids:
        return "vector"
    return "bm25"
# endregion


# region Retrieve
def retrieve(question: str, top_k: int | None = None, collection_name: str | None = None,
             hybrid: bool | None = None, rerank: bool | None = None) -> list[Passage]:
    """Return the best passages for the question, best first."""
    collection = get_collection(collection_name)
    total = collection.count()
    if total == 0:
        return []

    # Use the settings when the caller did not choose.
    if not top_k:
        top_k = settings.top_k
    if hybrid is None:
        hybrid = settings.use_hybrid
    if rerank is None:
        rerank = settings.use_rerank

    how_many = settings.candidates if (hybrid or rerank) else top_k
    how_many = min(how_many, total)

    # Step 1: vector search.
    question_vector = get_embedder().encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
    found = collection.query(query_embeddings=[question_vector.tolist()], n_results=how_many, include=[])
    vector_ids = found["ids"][0]

    # Step 2: keyword search.
    keyword_ids = []
    if hybrid:
        keyword_ids = bm25_search(collection, question, how_many)

    # Step 3: merge both lists.
    best_ids = reciprocal_rank_fusion([vector_ids, keyword_ids])[:how_many]

    # Load the texts. Chroma may return them in another order, so use a dictionary.
    data = collection.get(ids=best_ids, include=["documents", "metadatas", "embeddings"])
    rows = {}
    for i, doc_id in enumerate(data["ids"]):
        rows[doc_id] = (data["documents"][i], data["metadatas"][i], data["embeddings"][i])

    passages = []
    for doc_id in best_ids:
        text, info, vector = rows[doc_id]
        similarity = round(float(question_vector @ vector), 3)
        found_by = who_found_it(doc_id, vector_ids, keyword_ids)
        passages.append(Passage(text, info["source"], info["page"], similarity, found_by=found_by))

    # Step 4: re-rank.
    if rerank:
        texts = [p.text for p in passages]
        scores = relevance(question, texts)
        for passage, score in zip(passages, scores):
            passage.relevance = round(score, 3)
        passages.sort(key=lambda p: p.relevance, reverse=True)
    else:
        for passage in passages:
            passage.relevance = max(passage.score, 0.0)
    return passages[:top_k]
# endregion
