"""Hands-on lab: see every part of the project working, one step at a time.

Usage:  python -m learn.lab          list the labs
        python -m learn.lab 3        run lab 3
        python -m learn.lab all      run every lab

Everything is kept in memory (a temporary ChromaDB), so the lab never changes
your real documents, and it can run while the web app is open.
Labs 4, 7 and 9 need Ollama running with llama3.2:3b. The guide is learn/GUIDE.md.
"""

import sys
import time
from pathlib import Path

from app.config import DATA_DIR

SAMPLE = DATA_DIR / "sample.txt"


# region Helpers
def title(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def short(text: str, n: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + "..."


_lab_collection = None


def lab_collection():
    """sample.txt in a temporary, in-memory ChromaDB collection."""
    global _lab_collection
    if _lab_collection is None:
        import chromadb

        from app.ingest import ingest_file

        client = chromadb.EphemeralClient()
        _lab_collection = client.get_or_create_collection(f"lab_{int(time.time())}")
        ingest_file(SAMPLE, _lab_collection)
    return _lab_collection


def use_lab_collection() -> None:
    """Make the real pipeline search the lab collection instead of your documents."""
    from app import retrieve, router

    retrieve.get_collection = lambda name=None, reset=False: lab_collection()
    router.get_collection = lambda name=None, reset=False: lab_collection()
# endregion


# region Lab 1: chunking
def lab1() -> None:
    """Chunking: cut a document into pieces small enough to search."""
    from app.config import settings
    from app.ingest import load_pages, split_text

    title("LAB 1  Chunking (app/ingest.py)")
    pages = load_pages(SAMPLE)
    print(f"{SAMPLE.name}: {len(pages)} page(s), {len(pages[0][1])} characters")
    print(f"Settings: chunk_chars={settings.chunk_chars}, chunk_overlap={settings.chunk_overlap}\n")
    chunks = split_text(pages[0][1])
    for i, chunk in enumerate(chunks):
        print(f"chunk {i}  ({len(chunk)} chars)  starts: {short(chunk, 60)!r}")
        print(f"{'':10}ends:   {chunk[-60:]!r}")
    print("\nNotice: each chunk is one or two whole sections. The splitter cuts at blank lines")
    print("first, then lines, then sentences. Only text longer than 900 characters is cut")
    print("inside, and then the last 150 characters repeat in the next chunk (the overlap).")
    print("Chunk ids look like 'sample.txt-p1-c0' (file, page, chunk number).")
# endregion


# region Lab 2: embeddings
def lab2() -> None:
    """Embeddings: text becomes a vector; similar meaning = similar vector."""
    from app.ingest import get_embedder

    title("LAB 2  Embeddings (bge-small, 384 numbers per text)")
    sentences = [
        "Employees get 24 days of paid annual leave.",
        "How much holiday do staff receive each year?",
        "The robot can lift 900 kilograms.",
        "Annual leave is 24 days.",
    ]
    vectors = get_embedder().encode(sentences, normalize_embeddings=True)
    print(f"Each text -> a vector of {vectors.shape[1]} numbers, e.g. {vectors[0][:5].round(3)} ...\n")
    print("Cosine similarity (1.0 = same meaning, near 0 = unrelated):")
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            print(f"  {float(vectors[i] @ vectors[j]):.2f}  {short(sentences[i], 40)!r} vs {short(sentences[j], 40)!r}")
    print("\nNotice: 'holiday ... staff' is close to 'annual leave ... employees' with no")
    print("shared words. That is why vector search finds meaning, not just keywords.")
# endregion


# region Lab 3: search
def lab3(question: str = "Who must safety incidents be reported to?") -> None:
    """Hybrid search: vector + BM25, merged with RRF, then re-ranked."""
    from app.config import settings
    from app.ingest import get_embedder
    from app.retrieve import QUERY_PREFIX, bm25_search, reciprocal_rank_fusion, relevance

    title("LAB 3  Hybrid search and re-ranking (app/retrieve.py)")
    collection = lab_collection()
    data = collection.get(include=["documents"])
    texts = dict(zip(data["ids"], data["documents"]))
    print(f"Question: {question!r}\n{collection.count()} chunks in the collection\n")

    vector = get_embedder().encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
    vector_ids = collection.query(query_embeddings=[vector.tolist()], n_results=collection.count())["ids"][0]
    print("1) Vector search (by meaning):    ", vector_ids)
    keyword_ids = bm25_search(collection, question, collection.count())
    print("2) BM25 keyword search (by words):", keyword_ids)
    fused = reciprocal_rank_fusion([vector_ids, keyword_ids])
    print("3) Merged with RRF, 1/(60+rank):  ", fused)

    scores = relevance(question, [texts[i] for i in fused])
    ranked = sorted(zip(fused, scores), key=lambda pair: pair[1], reverse=True)
    print("4) Cross-encoder re-rank (reads question + chunk together, 0..1):")
    for doc_id, score in ranked:
        print(f"   {score:.3f}  {doc_id}  {short(texts[doc_id], 55)!r}")
    print(f"\nThe best {settings.top_k} chunks (top_k) go to Llama. The best score is also used by")
    print("'retrieval confidence': risk = 1 - best relevance.")
# endregion


# region Lab 4: generation
def lab4() -> None:
    """Generation: the prompt Llama really sees, strict vs loose."""
    from app import generate as gen
    from app.router import find_passages

    title("LAB 4  Generation and prompts (app/generate.py)  [needs Ollama]")
    use_lab_collection()
    question = "Who is the CEO of Northwind Robotics?"
    passages = find_passages(question)
    texts = [p.text for p in passages]
    print("SYSTEM PROMPT (strict):\n" + gen.STRICT_SYSTEM)
    print("\nUSER MESSAGE starts with the numbered passages:\n" + short(gen.format_passages(texts), 300))
    print(f"\nQuestion: {question!r} (the CEO is NOT in the document)\n")
    strict = gen.generate_from_texts(question, texts)
    print("Strict prompt answer:", strict)
    print("  is_abstention ->", gen.is_abstention(strict))
    loose = gen.chat(gen.LOOSE_SYSTEM, question)
    print("\nLoose prompt, no passages:", short(loose, 200))
    print("\nNotice: with the strict prompt Llama refuses. Without rules or passages it answers")
    print("from memory: here it may refuse or may invent a name (run it a few times).")
    print("An invented answer like that is exactly what the detectors must catch.")
# endregion


# region Lab 5: sentences and claims
def lab5() -> None:
    """Answers are checked sentence by sentence; list items get their lead-in line."""
    from app.text import make_claims, split_sentences

    title("LAB 5  Sentences and claims (app/text.py)")
    answer = ("Employees get 24 days of leave. [1] Up to 5 days carry over. [1]\n"
              "The safety rules are:\n1. Safety shoes\n2. A high-visibility vest")
    print("Answer:\n" + answer + "\n")
    for start, end, text, claim in make_claims(split_sentences(answer)):
        print(f"  sentence: {text!r:42} -> claim checked: {claim!r}")
    print("\nNotice: citations [1] are removed, and '1. Safety shoes' alone proves nothing,")
    print("so it becomes 'The safety rules are: Safety shoes'. The line ending in ':' is dropped.")
# endregion


# region Lab 6: NLI
def lab6() -> None:
    """NLI: does the passage prove the sentence?"""
    from app.detectors.nli import entail_contra

    title("LAB 6  NLI claim checking (app/detectors/nli.py, DeBERTa)")
    premise = ("Every full-time employee receives 24 days of paid annual leave per year. "
               "Up to 5 unused days can be carried over to the next year.")
    hypotheses = [
        "Employees get 24 days of paid annual leave.",     # supported
        "Employees get 30 days of paid annual leave.",     # contradicted
        "Employees get a yearly bonus.",                   # not mentioned
        "Unused days can be carried over.",                # supported (partly)
    ]
    print(f"Premise (passage window): {premise!r}\n")
    print(f"{'entail':>7} {'contra':>7} {'risk':>6}  hypothesis (answer sentence)")
    for (entail, contra), hypothesis in zip(entail_contra([(premise, h) for h in hypotheses]), hypotheses):
        print(f"{entail:7.2f} {contra:7.2f} {1 - entail:6.2f}  {hypothesis}")
    print("\nrisk = 1 - entailment. 'Contradicted' needs contradiction >= 0.9 in one of the")
    print("3 most similar windows. The bonus sentence is 'neutral': not proved, so risky too.")
# endregion


# region Lab 7: judge, retrieval confidence, LettuceDetect
def lab7() -> None:
    """The other detectors on the same true and false sentences."""
    from app.detectors import judge, lettuce, retrieval
    from app.detectors.common import CheckInput
    from app.retrieve import relevance

    title("LAB 7  LLM judge, retrieval confidence, LettuceDetect  [judge needs Ollama]")
    context = SAMPLE.read_text(encoding="utf-8").split("Leave policy")[1].split("Equipment")[0].strip()
    answer = "Employees get 24 days of paid annual leave. Sick leave is 20 paid days per year."
    sentences = ["Employees get 24 days of paid annual leave.", "Sick leave is 20 paid days per year."]
    spans = [(0, 43), (44, len(answer))]
    inp = CheckInput("How much leave do employees get?", answer, spans, sentences, [context])
    print(f"Context: the leave section (it says sick leave is 10 days)\nAnswer:  {answer!r}\n")

    print("LLM judge (a second Llama prompt answers yes/no per sentence):")
    result = judge.run(inp)
    for sentence, risk, note in zip(sentences, result.sentence_risks, result.notes):
        print(f"  risk {risk:.2f}  {note:12} {sentence}")

    print("\nLettuceDetect (a model trained on RAGTruth marks unsupported words):")
    result = lettuce.run(inp)
    if result:
        for sentence, risk, note in zip(sentences, result.sentence_risks, result.notes):
            print(f"  risk {risk:.2f}  {short(note, 30):32} {sentence}")

    print("\nRetrieval confidence (never reads the answer; was the search good?):")
    for question in ["How much sick leave do employees get?", "What is the capital of France?"]:
        best = max(relevance(question, [context]))
        inp.relevance = [best]
        risk = retrieval.run(inp).sentence_risks[0]
        print(f"  best relevance {best:.2f} -> risk {risk:.2f}   {question!r}")
# endregion


# region Lab 8: scoring
def lab8() -> None:
    """From method risks to one score and a Safe / Check / Risky label."""
    from app import score, verify

    title("LAB 8  Combining the scores (app/score.py, app/verify.py)")
    weights, thresholds = score.load_profile(["nli", "retrieval"])
    print(f"Weights for the fast check (data/weights.json): {weights}")
    print(f"Thresholds: Check from {thresholds['check']}, Risky from {thresholds['risky']}\n")

    risks = {"nli": 0.9, "retrieval": 0.1}
    by_hand = (risks["nli"] * weights["nli"] + risks["retrieval"] * weights["retrieval"]) / \
              (weights["nli"] + weights["retrieval"])
    print(f"By hand: method risks {risks}")
    print(f"  score = ({risks['nli']}*{weights['nli']} + {risks['retrieval']}*{weights['retrieval']}) / "
          f"{weights['nli'] + weights['retrieval']:.1f} = {by_hand:.3f}")
    print(f"  score.combine -> {score.combine(risks, weights):.3f} -> label "
          f"{score.label_for(score.combine(risks, weights), thresholds)}")
    print("  An answer's risk per method is its WORST sentence (aggregate = max).\n")

    context = [SAMPLE.read_text(encoding="utf-8")]
    for answer in ["Employees receive 24 days of paid annual leave per year. [1]",
                   "Employees receive 30 days of paid annual leave per year. [1]"]:
        v = verify.verify_texts("How much annual leave?", answer, context, ["nli", "retrieval"], relevance=[0.99])
        print(f"Full check: {answer!r}\n  -> {v.label} {v.risk:.2f}   per method {v.method_risks}")
# endregion


# region Lab 9: the agent
def lab9() -> None:
    """The whole pipeline as a LangGraph agent, with chat memory."""
    from app import agent, generate as gen

    title("LAB 9  The agent loop (app/agent.py)  [needs Ollama]")
    use_lab_collection()
    print("Graph: condense -> retrieve -> generate -> verify -> (done | rewrite -> retrieve | abstain)\n")
    first = agent.run_agent("How many days of annual leave do employees get?")
    print("Q1:", first["question"], "\n  answer:", first["answer"])
    print(f"  label {first['verification'].label} {first['verification'].risk:.2f}   seconds {first['seconds']}")

    history = [(first["standalone"], first["answer"])]
    follow_up = "and how many can be carried over?"
    print(f"\nQ2 (follow-up): {follow_up!r}")
    print("  needs_history ->", gen.needs_history(follow_up))
    second = agent.run_agent(follow_up, history=history)
    print("  rewritten to:", second["standalone"])
    print("  answer:", second["answer"])
    print(f"  label {second['verification'].label} {second['verification'].risk:.2f}")
    print("\nWith auto-correct on (sidebar), a Risky answer goes to 'rewrite' (new query, the")
    print("flagged sentences are banned) and tries again, at most 2 times, then 'I don't know'.")
# endregion


# region Main
LABS = {"1": lab1, "2": lab2, "3": lab3, "4": lab4, "5": lab5, "6": lab6, "7": lab7, "8": lab8, "9": lab9}


def main(argv: list[str]) -> None:
    if not argv:
        print(__doc__)
        for number, lab in LABS.items():
            print(f"  {number}. {lab.__doc__}")
        return
    chosen = list(LABS) if argv[0] == "all" else argv
    for number in chosen:
        started = time.perf_counter()
        LABS[number]()
        print(f"\n(lab {number} took {time.perf_counter() - started:.1f}s)")


if __name__ == "__main__":
    main(sys.argv[1:])
# endregion
