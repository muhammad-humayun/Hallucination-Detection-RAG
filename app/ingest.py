"""Load a document, cut it into chunks, embed the chunks and store them in Chroma.

Usage:  python -m app.ingest data/sample.txt [more files...]  [--reset]
"""

import sys
import threading
from functools import lru_cache
from pathlib import Path

from app.config import CHROMA_DIR, settings


# region Shared resources
def local_first(load, name: str, **options):
    """Use the copy on this PC without asking the internet. Download only if it is missing."""
    try:
        return load(name, local_files_only=True, **options)
    except Exception:
        return load(name, **options)


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return local_first(SentenceTransformer, settings.embed_model, device="cpu")


_chroma_lock = threading.Lock()
_chroma_client = None


def get_client():
    """One Chroma client for the whole app. When two browser sessions created their own
    client at the same moment, one could get it half-started ("Could not connect to
    tenant default_tenant"); the lock makes the second session wait instead."""
    global _chroma_client
    with _chroma_lock:
        if _chroma_client is None:
            import chromadb

            _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        return _chroma_client


def get_collection(name: str | None = None, reset: bool = False):
    client = get_client()
    name = name or settings.collection
    if reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass  # nothing to delete yet
    return client.get_or_create_collection(name)
# endregion


# region Loading and chunking
class UnreadableFile(Exception):
    """The file has no text we can use. The message is written for the user."""


def read_text_file(path: Path) -> str:
    """Text files do not say how they are encoded, so try the common ways."""
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")   # Windows


def load_pages(path: Path) -> list[tuple[int, str]]:
    """Return (page number, text) pairs. A text file counts as one page."""
    if path.suffix.lower() != ".pdf":
        return [(1, read_text_file(path))]

    from pypdf import PdfReader

    pages = []
    try:
        page_number = 1
        for page in PdfReader(path).pages:
            pages.append((page_number, page.extract_text() or ""))
            page_number += 1
    except Exception as exc:
        raise UnreadableFile(f"{path.name} could not be read. It may be damaged or locked with a password.") from exc
    return pages


def split_text(text: str) -> list[str]:
    """Cut text into chunks. The splitter tries paragraphs first, then lines,
    then sentences, then words, so the chunks stay readable."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_chars,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for chunk in splitter.split_text(text):
        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)
    return chunks
# endregion


# region Ingest
def ingest_file(path: Path, collection) -> int:
    ids, texts, metas = [], [], []
    for page_no, page_text in load_pages(path):
        for i, chunk in enumerate(split_text(page_text)):
            ids.append(f"{path.name}-p{page_no}-c{i}")
            texts.append(chunk)
            metas.append({"source": path.name, "page": page_no})
    if not texts:
        raise UnreadableFile(f"{path.name} has no text. A scanned PDF contains only pictures of text.")
    # Remove this file's old chunks first so a re-upload never leaves stale ones.
    collection.delete(where={"source": path.name})
    vectors = get_embedder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    collection.upsert(ids=ids, documents=texts, metadatas=metas, embeddings=vectors.tolist())
    return len(texts)


def main(argv: list[str]) -> None:
    reset = "--reset" in argv
    files = [Path(a) for a in argv if not a.startswith("--")]
    if not files:
        print(__doc__)
        return
    collection = get_collection(reset=reset)
    for path in files:
        try:
            print(f"{path.name}: {ingest_file(path, collection)} chunks stored")
        except UnreadableFile as problem:
            print(problem)
    print(f"Collection now holds {collection.count()} chunks.")


if __name__ == "__main__":
    main(sys.argv[1:])
# endregion
