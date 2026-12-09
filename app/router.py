"""Choose how to answer: small talk, a question about the whole document, or a normal question.

Normal search finds the passages closest to the question. "What is this document
about?" is close to no passage at all, so it needs another kind of context."""

import re

from app import retrieve as ret
from app.ingest import get_collection
from app.retrieve import Passage

GREETING_REPLY = "Hello! Ask me a question about your documents."
OVERVIEW_PAGES = 10      # pages shown to the model for a whole-document question
OVERVIEW_CHARS = 350     # characters taken from each of these pages

# region Question type
_GREETING = re.compile(r"^\W*(hi|hello|hey|salam|assalam[ou] ?alaikum|thanks|thank you)\W*$", re.IGNORECASE)
_OVERVIEW = re.compile(
    r"\b(summari[sz]e|summary|overview|main (topics|points|ideas))\b.*\b(document|file|pdf|notes|it|this)\b"
    r"|^\W*(summari[sz]e|summary|overview)\W*$"
    r"|\bwhat (is|are) (this|the|these) (document|file|pdf|notes)s? (about|for)\b"
    r"|\bwhat does (this|the) (document|file|pdf) (cover|contain|say)\b", re.IGNORECASE)


def question_type(question: str) -> str:
    """"greeting", "overview" or "question"."""
    if _GREETING.search(question):
        return "greeting"
    if _OVERVIEW.search(question):
        return "overview"
    return "question"
# endregion


# region Passages
def spread(items: list, count: int) -> list:
    """Pick `count` items evenly from the whole list, so the end is covered too."""
    if len(items) <= count:
        return items
    picked = []
    for i in range(count):
        picked.append(items[i * len(items) // count])
    return picked


# region Overview passages
def chunk_number(chunk_id: str) -> int:
    """"notes.pdf-p3-c12" -> 12."""
    match = re.search(r"-c(\d+)$", chunk_id)
    return int(match.group(1)) if match else 0


def overview_passages(collection_name: str | None = None) -> list[Passage]:
    """Parts spread over every document.

    Long documents give the start of pages spread over the whole file. A short
    document (fewer pages than OVERVIEW_PAGES) also gives its later chunks, so a
    one-page text file is not summarised from its first chunk only."""
    data = get_collection(collection_name).get(include=["documents", "metadatas"])
    chunks = []   # (source, page, chunk number, text), in reading order
    for chunk_id, text, info in zip(data["ids"], data["documents"], data["metadatas"]):
        chunks.append((info["source"], info["page"], chunk_number(chunk_id), text))
    chunks.sort(key=lambda c: c[:3])

    page_starts = [c for c in chunks if c[2] == 0]
    if len(page_starts) >= OVERVIEW_PAGES:
        picked = spread(page_starts, OVERVIEW_PAGES)
    else:
        picked = spread(chunks, OVERVIEW_PAGES)

    passages = []
    for source, page, number, text in picked:
        passages.append(Passage(text[:OVERVIEW_CHARS], source, page, score=1.0, relevance=1.0,
                                found_by="overview"))
    return passages
# endregion


def find_passages(question: str) -> list[Passage]:
    if question_type(question) == "overview":
        return overview_passages()
    return ret.retrieve(question)
# endregion
