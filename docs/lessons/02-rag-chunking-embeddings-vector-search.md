# Lesson 2: The RAG pipeline (chunking, embeddings, vector search)

## The idea

RAG = Retrieval-Augmented Generation. Instead of asking the model from memory,
we first **retrieve** the relevant text and then let the model **generate** an
answer from it.

```
PDF -> chunks -> embeddings -> vector database        (done once, "ingest")
question -> embedding -> nearest chunks -> prompt -> answer   (every question)
```

## Chunking

A document is too long to give to the model whole, and a search over whole
documents is too coarse. So we cut it into **chunks** of about 150 words (900
characters) with a small **overlap** (150 characters), so a sentence cut at a
border still appears complete in one of the two chunks.

- Too small: a chunk loses its context ("He joined in 2014" - who?).
- Too large: the chunk mixes topics and the search gets less precise.

We use LangChain's `RecursiveCharacterTextSplitter`. "Recursive" means it tries
to cut at paragraph breaks first, then lines, then sentences, then words.

## Embeddings

An embedding model turns text into a list of numbers (a vector; ours has 384
numbers). Texts with a similar **meaning** get vectors that point in a similar
direction, even when they share no words:

- "annual leave" and "paid holidays" -> close together
- "annual leave" and "robot test floor" -> far apart

We use `BAAI/bge-small-en-v1.5`, a small model that runs well on a CPU.

## Vector search and cosine similarity

To compare two vectors we use **cosine similarity**: the cosine of the angle
between them. 1.0 = same direction (same meaning), 0 = unrelated. The vector
database (ChromaDB) stores every chunk's vector and returns the chunks closest
to the question's vector.

## Where it is in the code

- `app/ingest.py`: `load_pages` (PyPDF), `split_text` (chunking),
  `ingest_file` (embed and store).
- `app/retrieve.py`: `retrieve` embeds the question and asks Chroma for the
  nearest chunks.

Try it: `python -m app.ingest data\sample.txt` then `python -m app.ask "..."`.

## Viva questions

**Q: Why do you split documents into chunks?**
The model has a limited context window, and search works better on small pieces
that are about one thing. Overlap protects sentences at the borders.

**Q: What is an embedding?**
A vector of numbers that represents the meaning of a text. Similar meanings give
nearby vectors, so we can search by meaning instead of by exact words.

**Q: Why cosine similarity and not plain distance?**
Cosine looks only at direction, not length, so a long and a short text about the
same topic still match. Our vectors are normalised, so the two give the same ranking.
