"""Small text helpers used by many other files."""

import re

# Matches citations such as [1] or [1, 2].
SHORT_ITEM_WORDS = 8   # list items up to this length get the line above them

CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")

# Matches the gap after a sentence. A citation after the full stop stays with it.
SENTENCE_END = re.compile(r"(?<=[.!?])(?:\s*\[\d+(?:\s*,\s*\d+)*\])*\s+")

# Matches the start of a list item: "1. ", "2) ", "- ", "* " or a bullet.
LIST_MARK = re.compile(r"\s*(?:\d{1,2}[.)]|[-*\u2022])\s+")


# region Sentences
def split_line(answer: str, start: int, end: int) -> list[tuple[int, int]]:
    """Cut one line into sentences. A list number such as "1." never ends a sentence."""
    positions = []
    mark = LIST_MARK.match(answer, start, end)
    search_from = mark.end() if mark else start
    piece_start = start
    for match in SENTENCE_END.finditer(answer, search_from, end):
        positions.append((piece_start, match.end()))
        piece_start = match.end()
    if piece_start < end:
        positions.append((piece_start, end))
    return positions


def split_sentences(answer: str) -> list[tuple[int, int, str]]:
    """Cut an answer into sentences and list items. Each item is (start, end, text)."""
    # Step 1: go line by line, because a new line starts a new statement.
    positions = []
    line_start = 0
    for line in answer.splitlines(keepends=True):
        positions.extend(split_line(answer, line_start, line_start + len(line)))
        line_start += len(line)

    # Step 2: keep only pieces that contain real words.
    sentences = []
    for start, end in positions:
        text = answer[start:end].strip()
        words_only = CITATION.sub("", text)
        if re.search(r"[^\W\d_]", words_only) or re.search(r"\d", LIST_MARK.sub("", words_only + " ", 1).strip(" .")):
            sentences.append((start, end, text))
    return sentences


def is_list_item(text: str) -> bool:
    return LIST_MARK.match(text) is not None


def make_claims(sentences: list[tuple[int, int, str]]) -> list[tuple[int, int, str, str]]:
    """Turn sentences into claims that can be checked alone: (start, end, text, claim).

    In a list the meaning comes from the line above it. "1. Honesty" alone proves
    nothing, so it becomes "The six principles of ethics are: Honesty".
    The line above the list ("... are:") makes no claim itself, so it is left out."""
    claims = []
    lead = ""
    for i, (start, end, text) in enumerate(sentences):
        clean = strip_citations(text)
        next_is_item = i + 1 < len(sentences) and is_list_item(sentences[i + 1][2])
        if is_list_item(text):
            item = LIST_MARK.sub("", clean + " ", count=1).strip()
            if lead and len(item.split()) <= SHORT_ITEM_WORDS:
                item = f"{lead} {item}"
            claims.append((start, end, text, item))
            continue
        if clean.endswith(":") and next_is_item:
            lead = clean
            continue
        lead = ""
        claims.append((start, end, text, clean))
    return claims


def strip_citations(text: str) -> str:
    """Remove [1], [2] and so on from the text."""
    without_citations = CITATION.sub("", text)
    # "24 days ." becomes "24 days."
    tidy = re.sub(r"\s+([.!?,])", r"\1", without_citations)
    return tidy.strip()
# endregion


# region Chunks and windows
def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Cut text into pieces of `size` words. Neighbours share `overlap` words."""
    words = text.split()
    if not words:
        return []

    step = max(size - overlap, 1)
    chunks = []
    start = 0
    while True:
        piece = words[start:start + size]
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
        start += step
    return chunks


def sentence_windows(text: str, size: int, max_words: int = 120) -> list[str]:
    """Cut a passage into overlapping groups of `size` sentences.

    The NLI model works best on short text. Text without full stops (a resume,
    a table) would give one huge group, so long groups are cut again by words."""
    sentences = []
    for piece in re.split(r"(?<=[.!?])\s+", text):
        if piece.strip():
            sentences.append(piece)

    if len(sentences) <= size:
        groups = [text]
    else:
        groups = []
        for i in range(len(sentences) - size + 1):
            groups.append(" ".join(sentences[i:i + size]))

    windows = []
    for group in groups:
        if len(group.split()) > max_words:
            windows.extend(chunk_words(group, 100, 30))
        else:
            windows.append(group)
    return windows


def tokenize(text: str) -> list[str]:
    """Lower-case words without punctuation, for keyword search."""
    return re.findall(r"[a-z0-9]+", text.lower())
# endregion
