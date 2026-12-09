# Lesson 3: Hybrid search and re-ranking

## The problem with vector search alone

Embeddings capture meaning, but they are weak on exact tokens: a name, a code, a
number. A question about "INV-2041-0077" or "Carrier Two" may not land near the
right chunk, because the embedding model has no special meaning for those tokens.

## BM25: keyword search

BM25 is the classic search-engine formula. A chunk scores high when it contains
the question's words, especially **rare** words, and it adjusts for chunk length.
It knows nothing about meaning, but it never misses an exact match.

| | Vector search | BM25 |
|---|---|---|
| Finds synonyms ("holiday" for "leave") | Yes | No |
| Finds exact names and numbers | Weak | Yes |

They fail in different ways, so we run both. That is **hybrid search**.

## Reciprocal rank fusion (RRF)

The two searches return scores on different scales, so we cannot add them. RRF
uses only the **rank**: a chunk gets `1 / (60 + rank)` from each list it appears
in, and the totals are sorted.

Example: chunk A is 1st in vector and 3rd in BM25 -> 1/61 + 1/63 = 0.0323.
Chunk B is 2nd in vector only -> 1/62 = 0.0161. A wins, because both searches
agree on it.

## Re-ranking with a cross-encoder

The first stage is fast but rough: question and chunk are embedded
**separately**. A **cross-encoder** reads the question and the chunk
**together**, so it can judge "does this passage actually answer this
question?". It is much more accurate but too slow to run on every chunk.

So: fetch 20 candidates with the fast searches, let the cross-encoder
(`ms-marco-MiniLM-L-6-v2`) score those 20, keep the best 4.

The cross-encoder's score (0 to 1) is also our **retrieval confidence**: if even
the best passage scores low, the search found nothing useful (see lesson 7).

## Where it is in the code

`app/retrieve.py`: `bm25_search`, `reciprocal_rank_fusion`, `relevance`
(the cross-encoder) and `retrieve`, which ties them together. Each returned
passage records `found_by` (vector, bm25 or both) and its `relevance`.

## Viva questions

**Q: What is hybrid search?**
Running a meaning-based search (embeddings) and a word-based search (BM25) and
merging the results, because each catches cases the other misses.

**Q: Why rank fusion instead of adding the two scores?**
The scores are on different scales (cosine is 0-1, BM25 is unbounded). Ranks are
comparable, and RRF needs no tuning.

**Q: What is the difference between a bi-encoder and a cross-encoder?**
A bi-encoder embeds question and passage separately (fast, can be pre-computed).
A cross-encoder reads them together (slow, more accurate). We use the first to
find candidates and the second to pick the best.
