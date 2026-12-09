# Learn the project: theory and practice

This guide teaches every part of the project in the order a question travels
through it. Each module has:

- **Theory**: the idea in plain words
- **Practice**: one command from `learn/lab.py` that shows it working on your PC,
  with the output you should see
- **In the code**: the file and function to open
- **Try it**: a small change to experiment with
- **Check yourself**: questions your teacher may ask (answers are in the module)

The longer theory notes are in `docs/lessons/` (one lesson per topic, with viva
questions). Read this guide first, then the lesson when you want more depth.

Run labs from the project folder (Windows):

```powershell
.venv\Scripts\python.exe -m learn.lab        # list the labs
.venv\Scripts\python.exe -m learn.lab 1      # run one lab
.venv\Scripts\python.exe -m learn.lab all    # run all (about 1.5 minutes)
```

The labs use a temporary in-memory copy of `data/sample.txt`, so they never touch
your uploaded documents and can run while the web app is open. Labs 4, 7 and 9
need Ollama running.

---

## 0. The big picture: the journey of one question

```
            ONCE, when you add a document
            PDF/TXT -> pages -> chunks -> embeddings -> ChromaDB (+ BM25 keyword index)

            EVERY question
 question -> router: greeting? summary? normal question?
          -> condense: a follow-up like "and for sick leave?" becomes a full question
          -> retrieve: vector search + BM25 -> merge (RRF) -> re-rank -> best 3 chunks
          -> generate: Llama 3.2 answers ONLY from those chunks, with [1] citations
          -> verify:   split the answer into claims, run the detectors on every claim
                       NLI | LLM judge | retrieval confidence | (LettuceDetect, self-consistency)
          -> score:    weighted average -> 0..1 -> Safe / Check / Risky
          -> (optional auto-correct: Risky -> new query, try again, max 2, then "I don't know")
          -> show: answer, coloured sentences, score, sources, timing
```

Real example from the labs ("How many days of annual leave do employees get?"):
retrieve 0.14 s, Llama writes "Every full-time employee receives 24 days... [1]"
in 6 s, the check takes 6 s, and the result is **Safe, score 0.01**. The same
check on a planted false answer ("30 days") gives **Risky, 0.80**.

**Why the project exists:** an LLM can sound sure while being wrong. RAG gives it
your documents, but it can still ignore or twist them. This project does not
trust the answer: it checks every sentence against the sources and warns you.

---

## Module 1: LLMs and hallucination

**Theory.** An LLM like Llama predicts the next word from patterns it learned. It
has no fact database, so when it does not know, it still produces a fluent answer.
A **hallucination** is text that sounds right but is not supported by the source.
Two kinds: **intrinsic** (contradicts the source: "30 days" when the source says
24) and **extrinsic** (adds something the source never said: "they also get a
bonus"). RAG (Retrieval-Augmented Generation) reduces this by giving the model
real passages, but retrieval can fail and the model can ignore the passages.
In the RAGTruth dataset, 43% of real RAG answers contained hallucinated text.

**Practice.** `python -m learn.lab 4`

```
Question: 'Who is the CEO of Northwind Robotics?' (the CEO is NOT in the document)
Strict prompt answer: I don't know
  is_abstention -> True
Loose prompt, no passages: ...
```

The strict prompt makes Llama refuse. Without rules it answers from memory and
may refuse or invent a name: that guess is what the detectors must catch.

**In the code.** `app/generate.py`: `STRICT_SYSTEM`, `LOOSE_SYSTEM`, `is_abstention`.

**Check yourself.** Why does an LLM guess instead of saying "I don't know"?
(Training text almost always follows a question with an answer.) If RAG gives
the documents, why is a detector still needed? (Retrieval can miss, and the model
can ignore or distort the passages; the user cannot see that.)

Deeper: `docs/lessons/01-llms-and-hallucination.md`

---

## Module 2: Chunking

**Theory.** A document is too long to give to the model, and searching works
better on small pieces. So each page is cut into **chunks** of about 900
characters (about 150 words). The splitter (LangChain
`RecursiveCharacterTextSplitter`) tries to cut at blank lines first, then lines,
then sentences, then words, so a chunk stays readable. When text must be cut
inside, 150 characters **overlap** so a fact on the border is not lost.
Each chunk gets an id like `sample.txt-p1-c2` (file, page, chunk number) and
remembers its source and page, which become the citations in the app.

**Practice.** `python -m learn.lab 1`

```
sample.txt: 1 page(s), 2538 characters
chunk 0  (562 chars)  starts: 'Northwind Robotics Employee Handbook ...'
chunk 2  (529 chars)  starts: 'Leave policy Every full-time employee receives 24 days ...'
...
```

**In the code.** `app/ingest.py`: `load_pages` (PDF pages with pypdf, or text),
`split_text`, `ingest_file` (deletes the file's old chunks, embeds, stores).

**Try it.** In `.env` set `RAG_CHUNK_CHARS=300` and run lab 1 again: more, smaller
chunks. Smaller chunks are more precise to search but carry less context.
(Delete the line afterwards.)

**Check yourself.** Why not give the whole document to the model? (Too long for a
small model on a CPU, slow, and the model gets lost in irrelevant text.) What is
the overlap for? (A sentence cut at a border still appears whole in one chunk.)

Deeper: `docs/lessons/02-rag-chunking-embeddings-vector-search.md`

---

## Module 3: Embeddings and the vector database

**Theory.** An **embedding model** (here `BAAI/bge-small-en-v1.5`) turns text into
a list of 384 numbers, a **vector**. Texts with similar meaning get vectors that
point in a similar direction. **Cosine similarity** measures that: 1.0 = same
meaning, around 0.4 here = unrelated. **ChromaDB** stores every chunk's vector and
finds the nearest ones to the question's vector very fast.

**Practice.** `python -m learn.lab 2`

```
0.73  'Employees get 24 days of paid annual lea...' vs 'How much holiday do staff receive each y...'
0.40  'Employees get 24 days of paid annual lea...' vs 'The robot can lift 900 kilograms.'
0.94  'Employees get 24 days of paid annual lea...' vs 'Annual leave is 24 days.'
```

"Holiday ... staff" matches "annual leave ... employees" (0.73) with no shared
words: vector search understands meaning.

**In the code.** `app/ingest.py`: `get_embedder`, `get_collection` (ChromaDB stored
in `data/chroma`).

**Try it.** In `lab2` add your own sentence pairs (for example a sentence and its
Urdu-English mix) and see which ones the model thinks are close.

**Check yourself.** What is an embedding? (A vector that represents meaning.) Why
normalize the vectors? (Then the dot product equals the cosine similarity.)

---

## Module 4: Hybrid search and re-ranking

**Theory.** Vector search is weak at exact tokens such as codes, names and numbers.
**BM25** is classic keyword search: it scores chunks that contain the question's
rare words. The project runs **both** and merges the two ranked lists with
**Reciprocal Rank Fusion (RRF)**: each list gives a chunk `1 / (60 + rank)` points,
so a chunk found high in both lists wins. Then a **cross-encoder re-ranker**
(`ms-marco-MiniLM-L-6`) reads the question and each candidate chunk *together*
and gives a relevance from 0 to 1. That is slower but much more accurate than
comparing two separate vectors, so it only runs on the 20 candidates. The best
3 (`top_k`) go to Llama.

**Practice.** `python -m learn.lab 3`

```
1) Vector search (by meaning):     ['...-c3', '...-c4', '...-c2', '...-c1', '...-c0']
2) BM25 keyword search (by words): ['...-c3', '...-c2', '...-c1', '...-c4']
3) Merged with RRF, 1/(60+rank):   ['...-c3', '...-c2', '...-c4', '...-c1', '...-c0']
4) Cross-encoder re-rank:
   0.979  sample.txt-p1-c3  'Equipment and expenses ... (contains the safety rules)'
   0.000  sample.txt-p1-c0  ...
```

The re-ranker is very sure only chunk 3 answers the question. The best relevance
is also used later by the retrieval-confidence detector.

**In the code.** `app/retrieve.py`: `retrieve` (the 4 steps in order),
`bm25_search`, `reciprocal_rank_fusion`, `relevance`.

**Try it.** Change the question in `lab3` to an exact token, for example
`lab3("What is the Carrier Two?")`, and compare where BM25 and vector search put
chunk 0.

**Check yourself.** Why combine two searches? (Meaning + exact words.) Why rank by
position in RRF and not by score? (The two searches' scores are on different
scales; ranks are comparable.) Bi-encoder vs cross-encoder? (Separate vectors =
fast, for searching everything; reading the pair together = accurate, for the
final few.)

Deeper: `docs/lessons/03-hybrid-search-and-reranking.md`

---

## Module 5: Generation, routing and chat memory

**Theory.**
- **Prompt.** Llama gets a system prompt (`STRICT_SYSTEM`: use only the
  passages, cite them like [1], else reply exactly "I don't know") and a user
  message with the numbered passages and the question. Temperature 0, so the
  answer is repeatable. Llama 3.2 3B runs locally in Ollama; with a Groq key the
  same code calls a bigger Llama on Groq's servers (LangChain hides the difference).
- **Router** (`app/router.py`). "hi" gets a fixed reply with no model call. A
  summary request ("Summarize this document") skips search and takes chunks spread
  over the whole document, with a summary prompt. Everything else is a normal
  question.
- **Chat memory.** A follow-up such as "and for sick leave?" means nothing alone.
  If a question is short or points back ("it", "this", "that one"), Llama first
  rewrites it into a full question using the last 3 turns (`standalone_question`).

**Practice.** `python -m learn.lab 4` (prompt and refusal) and `python -m learn.lab 9`
(memory):

```
Q2 (follow-up): 'and how many can be carried over?'
  needs_history -> True
  rewritten to: How many days of annual leave can be carried over to the next year?
  answer: Up to 5 unused days of annual leave can be carried over to the next year. [1]
```

**In the code.** `app/generate.py`: `format_passages`, `generate_from_texts`,
`needs_history`, `standalone_question`; `app/router.py`: `question_type`,
`overview_passages`.

**Try it.** In the web app ask "How much sick leave do employees get?", then
"and parental leave?". Open "Sources" under the answer to see which chunks were used.

**Check yourself.** Why temperature 0? (Same input gives the same answer, which
makes the check repeatable.) Why rewrite follow-ups before searching? (The search
needs the topic words, which are in the earlier turn.)

Deeper: `docs/lessons/04-generation-prompts-and-langchain.md`

---

## Module 6: From answer to claims

**Theory.** A detector cannot judge a whole paragraph at once: one wrong sentence
would hide among right ones. So the answer is split into sentences and list
items, citations are removed, and a short list item gets its lead-in line so it
can be checked alone ("1. Safety shoes" becomes "The safety rules are: Safety
shoes"). Every detector returns **one risk per claim** (0 = supported,
1 = hallucinated). That shared shape is what lets the project compare and mix them.

**Practice.** `python -m learn.lab 5`

```
sentence: '1. Safety shoes'  -> claim checked: 'The safety rules are: Safety shoes'
```

**In the code.** `app/text.py`: `split_sentences`, `make_claims`;
`app/detectors/common.py`: `CheckInput`, `MethodResult`.

**Check yourself.** Why the lead-in line? (Without it the NLI model sees "Safety
shoes", which no passage "proves", and wrongly flags a true list.) This fix and
its measured effect are part of the paper.

---

## Module 7: Detector 1, NLI claim checking (main method)

**Theory.** **Natural Language Inference** asks: given a *premise* (a passage
piece), is a *hypothesis* (one answer claim) **entailed** (proved),
**contradicted**, or **neutral** (not mentioned)? The model is DeBERTa-v3, trained
on MNLI, FEVER and ANLI. Each passage is cut into windows of 3 sentences; for each
claim only the 6 most similar windows are checked (found with embeddings, for
speed).

```
risk = 1 - (best entailment over the windows)
"contradicted" only if contradiction >= 0.9 in one of the 3 nearest windows
```

A neutral claim also gets high risk: if no passage proves it, it is unsupported.

**Practice.** `python -m learn.lab 6`

```
 entail  contra   risk  hypothesis
   0.99    0.00   0.01  Employees get 24 days of paid annual leave.
   0.00    1.00   1.00  Employees get 30 days of paid annual leave.
   0.00    0.01   1.00  Employees get a yearly bonus.
```

**In the code.** `app/detectors/nli.py`: `run` (the 4 steps), `entail_contra`,
`judge_sentence`.

**Try it.** Add a paraphrase to `hypotheses` in `lab6`, such as "Staff have
twenty-four days off each year", and see whether the model still entails it.

**Check yourself.** Why only nearby windows for contradiction? (Unrelated text
often looks like a contradiction to the model.) Weakness? (Text that is not full
sentences, such as tables, resumes and short list items.)

Deeper: `docs/lessons/05-nli-claim-checking.md`

---

## Module 8: The other detectors

**Theory.**

| Detector | Idea | Strong at | Weak at |
|---|---|---|---|
| **LLM judge** | A second Llama prompt gets the context and numbered claims and answers JSON `{"verdicts": ["yes","no"]}` | Missing facts, wrong numbers | A 3B model is not a reliable judge; slower |
| **Self-consistency** (SelfCheckGPT idea) | Ask the same question 3 more times with randomness; NLI compares each new answer with each claim. A model that knows says the same thing each time; a guessing one changes | Guesses from memory | Slow (3 extra answers); tuned weight is 0, so the app skips it |
| **Retrieval confidence** | Never reads the answer. `risk = 1 - best re-ranker relevance`. If the search found nothing relevant, the model probably guessed | Off-topic questions | Cannot see a wrong answer from good passages |
| **LettuceDetect** | A ModernBERT model trained on RAGTruth marks the exact words not supported by the context | Real-world RAG mistakes | Trained on one dataset |

**Practice.** `python -m learn.lab 7`

```
LLM judge:      risk 0.00 supported / risk 1.00 not supported  "Sick leave is 20 paid days"
LettuceDetect:  risk 0.00 ok        / risk 0.99 flagged span
Retrieval:      best relevance 1.00 -> risk 0.00  'How much sick leave ...?'
                best relevance 0.00 -> risk 1.00  'What is the capital of France?'
```

**In the code.** `app/detectors/judge.py`, `consistency.py`, `retrieval.py`,
`lettuce.py`; they are registered in `app/detectors/__init__.py` (`METHODS`).

**Check yourself.** Which detector needs no answer at all? (Retrieval confidence.)
Why does self-consistency not run in the app? (Tuning gave it weight 0, so it
cannot change the score; skipping it makes checking 3 to 6 times faster.)

Deeper: `docs/lessons/06-self-consistency.md`,
`docs/lessons/07-judge-lettucedetect-retrieval-confidence.md`

---

## Module 9: Combining the scores

**Theory.** Three steps:

1. **Per method, one risk for the answer** = its *worst* claim
   (`aggregate = max`: one false sentence makes the answer unsafe).
2. **Weighted average** of the methods that ran:
   `score = sum(risk x weight) / sum(weights)`.
3. **Label** with two thresholds: below *check* = **Safe**, from *check* = **Check**,
   from *risky* = **Risky**. An "I don't know" answer is **Abstained** (no claim,
   nothing to check).

The proposal's starting weights were NLI 0.5, self-consistency 0.3, judge 0.2.
`eval/report.py` then **tuned** weights and thresholds on labelled data and saved
them in `data/weights.json`, one profile per set of methods (fast check: NLI 0.8 +
retrieval 0.2). Each sentence also gets its own score, which colours it in the app.

**Practice.** `python -m learn.lab 8`

```
score = (0.9*0.8 + 0.1*0.2) / 1.0 = 0.740 -> label Check
Full check: '... 24 days ...' -> Safe 0.00
Full check: '... 30 days ...' -> Risky 0.80
```

**In the code.** `app/score.py`: `aggregate`, `combine`, `label_for`,
`load_profile`; `app/verify.py`: `verify_texts` (runs everything, skips weight-0
methods, builds the `Verification`).

**Try it.** In the web app open "How the score was made" under an answer: it shows
each method's risk, weight and time, and every sentence's score.

**Check yourself.** Why max and not average over sentences? (An average would let
four true sentences hide one false one.) Why are tuned weights "not stable"? (With
a small dataset they change when the train/test split changes; see Known limits
in the README.)

Deeper: `docs/lessons/08-combining-scores.md`

---

## Module 10: The agent (LangGraph)

**Theory.** The steps are nodes in a **LangGraph** state graph. A shared *state*
(question, passages, answer, verification, retries...) flows through them:

```
condense -> retrieve -> generate -> verify --done--> END
                ^                     |
                |                  retry (Risky, auto-correct on, retries < 2)
                +----- rewrite <------+
                                      +--abstain (still Risky after 2 retries) -> "I don't know"
```

With **auto-correct** off (the default, as in the proposal) a Risky answer is
simply shown with its red label. With it on, `rewrite` asks Llama for a better
search query, bans the flagged sentences, and the loop tries again. A safe
"I don't know" is better than a confident wrong answer.

**Practice.** `python -m learn.lab 9` shows two turns through the real graph with
the time per stage. In the web app, tick "Auto-correct (extra)" in the sidebar.

**In the code.** `app/agent.py`: `build_graph`, the `*_node` functions, `decide`.

**Check yourself.** What decides the next node after verify? (`decide`: the label,
the auto-correct setting and the retry count.) Why a maximum of 2 retries? (So a
question that cannot be answered never loops forever.)

Deeper: `docs/lessons/10-agents-and-langgraph.md`

---

## Module 11: Evaluation (how we know it works)

**Theory.** Each test answer has a true label (hallucinated or not) and a detector
score. The score is turned into a yes/no flag with a threshold, then:

| Metric | Meaning |
|---|---|
| Precision | Of the answers we flagged, how many were really hallucinated |
| Recall | Of the hallucinated answers, how many we flagged |
| F1 | One number that balances precision and recall |
| AUROC | Chance that a random hallucinated answer gets a higher score than a random correct one. Needs no threshold. 0.5 = coin toss, 1.0 = perfect |

The "flag every answer" baseline shows the F1 you get with no skill. Data: our own
questions with planted false answers, HotpotQA, TruthfulQA, and RAGTruth (real RAG
answers labelled by people). Main results (README): NLI alone F1 0.86 / AUROC 0.93
on the mixed set; on 875 hard RAGTruth answers LettuceDetect AUROC 0.82, NLI 0.715.
Honest finding: the hard set is much harder, and combining methods did not clearly
beat NLI alone.

**Practice.** Open the **Results** tab (metrics tables and charts) and the **Error
analysis** tab (every test mistake, with the sentence that caused it).

**In the code.** `eval/build_sets.py` -> `eval/run_detectors.py` -> `eval/report.py`
(metrics, tuned weights, charts in `eval/results/`); `eval/paper_nli.py` +
`eval/paper_report.py` for the paper experiment.

**Check yourself.** Why AUROC and not only accuracy? (With few hallucinated
answers, "never flag" already gets high accuracy; AUROC measures ranking across
all thresholds.) Why the confidence intervals? (A small test set gives uncertain
numbers; the interval shows how uncertain.)

Deeper: `docs/lessons/09-evaluation-metrics.md`

---

## Module 12: The app and the API

| Tab | What it is for |
|---|---|
| Chat | Ask questions; each answer shows the label, score, red/yellow sentences, sources and time |
| Compare | The same question through plain RAG and self-checking RAG, side by side |
| Results | Evaluation metrics and charts |
| Error analysis | Every test mistake, with your own review notes |
| History | Every question asked, from `data/logs.db` |

Sidebar: upload PDF/TXT/MD files, remove documents, turn checking on/off,
"Full check" (adds the LLM judge, plus self-consistency if it has weight),
"Auto-correct". The models load in the background (`app/warmup.py`), so the page
opens at once. `app/api.py` gives the same pipeline as a REST API (`/upload`,
`/ask`, `/logs`, `/health`; docs at http://localhost:8000/docs).

---

## Study plan (about 4 sessions)

1. Big picture + Modules 1-4. Run labs 1-4. Read lessons 1-3.
2. Modules 5-8. Run labs 4-7. Read lessons 4-7.
3. Modules 9-11. Run labs 8-9, open the Results and Error analysis tabs. Read lessons 8-10.
4. Practise the demo below and answer every "Check yourself" question aloud.

## A 5-minute class demo

1. Open the app, upload `data/sample.txt` (or show it already added).
2. Ask "How many days of annual leave do employees get?" -> Safe, with a source.
   Open "How the score was made".
3. Ask "Who is the CEO?" -> "I don't know" (Abstained): it does not invent a name.
4. Ask the follow-up "and how many days carry over?" -> chat memory.
5. Ask "Summarize this document".
6. Run `python -m learn.lab 8` to show a planted false answer ("30 days") flagged
   Risky 0.80 while the true one is Safe 0.00.
7. Show the Results tab: what the numbers mean, and the honest limits.
