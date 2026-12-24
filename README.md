# Hallucination Detection in Retrieval-Augmented Generation (RAG) Systems

A RAG assistant built with Llama, LangChain and ChromaDB that answers questions
from your documents and scores every answer for hallucination. The detection
methods are combined into one score from 0 to 1 and a label: Safe, Check or Risky.
With the optional auto-correct, a risky answer is retried, then the assistant says
"I don't know".

## How it works

```
Documents -> chunks -> embeddings -> ChromaDB

Question -> Retrieve (vector + BM25, fused, re-ranked)
         -> Generate (Llama 3.2 through Ollama, with citations)
         -> Detect   (NLI 0.5 + self-consistency 0.3 + LLM judge 0.2 until tuned,
                      optional: retrieval confidence, LettuceDetect)
         -> Score    (weighted mix, 0..1) -> Safe / Check / Risky
               optional auto-correct: Risky -> rewrite and retry (max 2) -> abstain
```

## Detection methods

| Method | Proposal | Idea | Speed |
|---|---|---|---|
| NLI claim check | Method 1 | Does a passage entail each answer sentence? | Fast |
| Self-consistency | Method 2 | Ask again 3 times; disagreement means guessing | Slow (deep check) |
| LLM judge | Method 3 | A second Llama prompt fact-checks each sentence | Slow (deep check) |
| Retrieval confidence | Method 4 | Was the best passage relevant to the question? | Fast |
| LettuceDetect | Extra | Encoder trained on RAGTruth marks unsupported words | Fast |

**Default score (from our paper).** On 875 RAGTruth QA answers LettuceDetect was the strongest
single detector (AUROC 0.824), and adding NLI to break its ties gave 0.854. The app therefore
scores answers as `0.9 × LettuceDetect + 0.1 × NLI`, with Check from 0.45 and Risky from 0.89.
Retrieval confidence (0.528) and self-consistency get no weight. The LLM judge (0.565) can be
switched on in the app, but it is shown for information only and does not change the score.

**Safety net.** LettuceDetect gives 0 to some clear errors (a handbook answer with 30 days of
leave instead of 24). So when NLI is almost certain (0.99 or more) that a sentence is not
supported, the label is at least Check, whatever the score. On our 140 mixed answers this cut
the wrong answers labelled Safe from 23 to 11 of 69, and moved 5 more of the 71 correct answers
to Check. The 0.99 limit was chosen on these same answers.

**Learn it:** [docs/Learning_Guide.pdf](docs/Learning_Guide.pdf) explains every topic with YouTube
links, our research paper in plain words, and what changed in the app because of it.

**Read the paper:** [docs/paper/Research_Paper.pdf](docs/paper/Research_Paper.pdf), *Claim Segmentation and
Detector Combination for Hallucination Detection in Retrieval-Augmented Generation: An Evaluation on RAGTruth*.

## Project layout

| Path | Job |
|---|---|
| `app/config.py` | All settings |
| `app/ingest.py` | PDF/text -> chunks (LangChain splitter) -> embeddings -> Chroma |
| `app/retrieve.py` | Hybrid search, reciprocal rank fusion, cross-encoder re-ranking |
| `app/generate.py` | LangChain chain: prompt -> ChatOllama -> text |
| `app/detectors/` | One file per detection method, one common interface |
| `app/score.py` | Aggregation, weighted mix, thresholds and labels |
| `app/verify.py` | Runs the methods and builds the final verdict |
| `app/router.py` | Greeting, whole-document question or normal question |
| `app/warmup.py` | Loads the models in the background, so the page opens at once |
| `app/agent.py` | LangGraph loop: verify, retry, abstain |
| `app/logs.py` | SQLite log of every question |
| `app/api.py` | FastAPI: `/upload`, `/ask`, `/logs`, `/health` |
| `app/ask.py` | Command-line entry point |
| `ui/streamlit_app.py` | Web UI: Chat, Compare, Results, Error analysis, History |
| `ui/error_page.py`, `eval/errors.py` | The Error analysis tab: every test mistake, with your own review |
| `eval/` | Test sets, detector runs, metrics, weight tuning, charts |
| `tests/` | Unit tests (no models needed) |
| `learn/` | Study guide and hands-on lab (`python -m learn.lab`) |
| `docs/lessons/` | Ten short lessons, one per topic, with viva questions |

## Learn how it works

[learn/GUIDE.md](learn/GUIDE.md) teaches every part (theory and practice) in the
order a question travels through the system. `python -m learn.lab 1` ... `9` shows
each part working: chunks, embeddings, search scores, NLI probabilities, the
detectors, the score maths and the agent loop.

## Setup, step by step

Using an AI coding agent (Codex, GitHub Copilot, Claude Code)? Give it the prompt in
[SETUP_FOR_AI_AGENT.md](SETUP_FOR_AI_AGENT.md): it lists everything to download and
checks that the project runs.

### 1. Install the tools

| Tool | Why | Get it |
|---|---|---|
| Python 3.11 | Runs the app | https://www.python.org/downloads/ (tick "Add Python to PATH") |
| Git | Downloads this project | https://git-scm.com/downloads |
| Ollama | Runs Llama 3.2 on your own computer | https://ollama.com/download |

You need about 8 GB of RAM and 6 GB of free disk space (Python packages, Llama and
the Hugging Face models). No graphics card is needed.

### 2. Download the project

```powershell
git clone https://github.com/muhammad-humayun/Hallucination-Detection-RAG.git
cd Hallucination-Detection-RAG
```

### 3. Create a virtual environment and install the packages

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

This takes 5-15 minutes (PyTorch is large). If a newer package version breaks
something, install the exact versions that were tested instead:
`pip install -r requirements.lock.txt`.

### 4. Download the Llama model

Start the Ollama app, then:

```powershell
ollama pull llama3.2:3b
```

### 5. (Optional) Settings

Copy `.env.example` to `.env` to change settings. Every setting in `app/config.py`
can be changed there with the `RAG_` prefix. For much faster answers you can put a
free Groq key in `.env` as `RAG_GROQ_API_KEY=...`; Llama then runs on Groq's
servers instead of your computer. Never commit `.env` (it is in `.gitignore`).

### 6. Add a document

```powershell
.venv\Scripts\python.exe -m app.ingest data\sample.txt
```

`data/sample.txt` is a small made-up company handbook for trying the app. You can
also upload your own PDF, TXT or MD files later in the web page.

### 7. Start the web app

```powershell
.venv\Scripts\python.exe -m streamlit run ui\streamlit_app.py
```

Open http://localhost:8501. The first start downloads the embedding, re-ranking,
NLI and LettuceDetect models into `models/` (about 2 GB, once). Try:

- "How many days of annual leave do employees get?" (answer with a Safe score)
- "Who is the CEO?" (not in the document, so it should say "I don't know")
- "Summarize this document"

### 8. Run the tests

```powershell
.venv\Scripts\python.exe -m pytest
```

The tests need no models and finish in a few seconds.

### Other ways to run it

```powershell
.venv\Scripts\python.exe -m app.ask "How many days of annual leave do employees get?"   # command line, full check
.venv\Scripts\python.exe -m app.ask "Who is the CEO?" --quick                          # NLI + retrieval only
.venv\Scripts\python.exe -m uvicorn app.api:app --port 8000                            # REST API, docs at /docs
```

### Common problems

| Message | Fix |
|---|---|
| "Is Ollama running with 'llama3.2:3b' pulled?" | Start the Ollama app and run `ollama pull llama3.2:3b` |
| "The document store could not be read" | Restart the app; if it repeats, click "Remove all documents" and add them again |
| Answers take a minute or more | Close other programs (the models need RAM), or use a Groq key (step 5) |

### Speed note

A method whose tuned weight is 0 cannot change the score, so the app does not run
it. With the current weights this skips self-consistency (three extra Llama answers)
and makes checking about 3-6 times faster with the same score. The evaluation
scripts still run every method.

Web UI: http://localhost:8501. API docs: http://localhost:8000/docs.

## Evaluation

```powershell
.venv\Scripts\python.exe -m eval.build_sets          # build the labelled test sets
.venv\Scripts\python.exe -m eval.run_detectors       # run every method (resumable)
.venv\Scripts\python.exe -m eval.compare_pipelines   # plain RAG vs self-checking RAG
.venv\Scripts\python.exe -m eval.report              # metrics, tuned weights, charts
.venv\Scripts\python.exe -m eval.split_check         # how much the split matters
```

Results are written to `eval/results/` (`REPORT.md`, `metrics.json`, four charts)
and the tuned weights to `data/weights.json`, which the app reads. Larger samples
can be run on Colab with, for example, `--ragtruth 300 --hotpot 150 --truthfulqa 100`.

## Results on the mixed test set (1 Dec 2026, 64 test answers, 31 hallucinated)

| System | F1 | AUROC | F1 over 61 random splits (95% range) |
|---|---|---|---|
| NLI alone | 0.86 | 0.93 | 0.82 (0.74-0.90) |
| Proposal formula 0.5/0.3/0.2 | 0.84 | 0.92 | 0.81 (0.74-0.87) |
| Tuned NLI + consistency + judge | 0.80 | 0.92 | 0.82 (0.74-0.88) |
| LettuceDetect | 0.77 | 0.84 | 0.76 (0.69-0.82) |
| Flag every answer (no skill) | 0.65 | 0.50 | 0.65 |

On the harder sets only (RAGTruth + HotpotQA) the proposal formula gets F1 0.60 on
average, close to flagging everything (0.57); LettuceDetect gets 0.76.

The 30 Nov numbers (NLI F1 0.90) used a sentence splitter that counted list numbers
such as "2." as claims. The 40 RAGTruth answers were scored again after the fix. The old
results are in `eval/results/backup_before_list_fix`.

## Results of the paper experiment (875 RAGTruth QA test answers, 160 hallucinated)

| System | AUROC (95% interval) | F1 |
|---|---|---|
| LettuceDetect (trained on RAGTruth) | 0.82 (0.78-0.87) | 0.68 |
| NLI, list-aware claims | 0.715 (0.67-0.76) | 0.39 |
| NLI, naive claims | 0.70 (0.66-0.75) | 0.37 |
| Number of words in the answer | 0.70 (0.66-0.75) | 0.38 |
| Retrieval confidence | 0.53 (0.47-0.58) | 0.31 |
| Flag every answer | 0.50 | 0.31 |

The list fix did not clearly improve NLI (+0.011, p = 0.33), and NLI did not beat the
length of the answer (+0.012, p = 0.63). Run it with `eval.paper_nli`, then
`eval.paper_report`; details in our paper, [docs/paper/Research_Paper.pdf](docs/paper/Research_Paper.pdf).

## Known limits

- The high scores come mostly from the easy examples (our own questions with
  hand-written false answers, and TruthfulQA).
- Combining methods did not clearly beat NLI alone, and the tuned weights change
  with the split, so they are not stable. Tuning gave self-consistency 0.0.
- Plain, strict and self-checking RAG gave identical outcomes on our 28 questions
  (18 correct, 10 refused): the questions are too easy to show a benefit.
- HotpotQA has only 5 hallucinated answers, and the judge gave hallucinated
  RAGTruth answers about the same faithfulness (0.73) as supported ones (0.72).

- Default evaluation samples are small (sized for a CPU), so the numbers have
  wide confidence intervals.
- HotpotQA and own-set labels come from text matching, not human reading.
- The LLM judge and self-consistency use a 3B model; a larger model should do better.
- NLI is unreliable on text that is not full sentences (resumes, tables).
