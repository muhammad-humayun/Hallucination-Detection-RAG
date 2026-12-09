# Setup prompt for an AI coding agent (Codex, GitHub Copilot, Claude Code, ...)

Copy everything below the line into your AI agent, opened in an empty folder on
your PC. It will install what is missing, set up the project, and check that it
works. It asks before installing programs on your computer.

---

You are setting up the Python project "Hallucination-Detection-RAG" on this computer
so that it runs correctly. Work step by step, run every command yourself, check the
output of each step before going on, and fix problems you meet. Ask me before you
install a program system-wide (Python, Git, Ollama). Do not change the project's
source code unless a step below fails and the fix is clearly needed; if you change
code, tell me exactly what and why.

## What the project is

A Streamlit web app that answers questions from uploaded documents with a local
Llama 3.2 model (through Ollama), and scores every answer for hallucination
(NLI, LLM judge, retrieval confidence, LettuceDetect, self-consistency). It uses
ChromaDB, sentence-transformers, LangGraph and PyTorch on the CPU. No GPU needed.

Repository: https://github.com/muhammad-humayun/Hallucination-Detection-RAG

## Requirements

| Item | Version / size | Notes |
|---|---|---|
| Python | **3.11** (tested with 3.11.9) | 3.12 may work; avoid 3.13+ (some packages have no wheels yet) |
| Git | any recent | to clone the repository |
| Ollama | any recent (tested 0.40) | https://ollama.com/download, must be running |
| Llama model | `llama3.2:3b`, about 2 GB | `ollama pull llama3.2:3b` |
| Python packages | about 2 GB | `requirements.txt` (exact tested versions: `requirements.lock.txt`) |
| Hugging Face models | about 2 GB | downloaded automatically on first run into `models/` |
| RAM | 8 GB minimum | the models stay in memory |
| Disk | about 7 GB free | |
| Internet | needed for the first run only | afterwards everything runs offline |

Hugging Face models the app downloads by itself (no account or token needed):
- `BAAI/bge-small-en-v1.5` (embeddings)
- `cross-encoder/ms-marco-MiniLM-L-6-v2` (re-ranking)
- `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (NLI claim check)
- `KRLabsOrg/lettucedect-base-modernbert-en-v1` (LettuceDetect)

## Steps

1. **Check the tools.** Run `python --version` (or `py -3.11 --version` on Windows),
   `git --version` and `ollama --version`. If one is missing or Python is not 3.11,
   tell me and offer to install it (Windows: `winget install Python.Python.3.11`,
   `winget install Git.Git`, `winget install Ollama.Ollama`; macOS: `brew install
   python@3.11 git ollama`). Use the Python 3.11 interpreter for every step below.

2. **Clone the project** and go into it:
   `git clone https://github.com/muhammad-humayun/Hallucination-Detection-RAG.git`
   then `cd Hallucination-Detection-RAG`.

3. **Create a virtual environment** named `.venv` inside the project with Python 3.11:
   - Windows: `py -3.11 -m venv .venv` and use `.venv\Scripts\python.exe` from now on
   - macOS/Linux: `python3.11 -m venv .venv` and use `.venv/bin/python` from now on
   Always call the venv's Python directly (`<venv-python> -m ...`), do not rely on
   activation.

4. **Install the packages:**
   - `<venv-python> -m pip install --upgrade pip`
   - On **Linux only**, install CPU PyTorch first so pip does not download the huge
     CUDA build: `<venv-python> -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
   - `<venv-python> -m pip install -r requirements.txt`
   - If installing or importing fails because of a version conflict, use the exact
     tested versions instead: `<venv-python> -m pip install -r requirements.lock.txt`
   - Check: `<venv-python> -c "import torch, chromadb, streamlit, langgraph, sentence_transformers, lettucedetect; print('ok')"`

5. **Start Ollama and download the model:** make sure the Ollama app/service is
   running (`ollama list` must work without error; if not, start the Ollama app or
   run `ollama serve` in a separate terminal), then `ollama pull llama3.2:3b`.
   Check: `ollama run llama3.2:3b "Say hi"` prints a reply.

6. **Optional settings.** Nothing is required. To change settings, copy
   `.env.example` to `.env` (every setting in `app/config.py` can be set there with
   the `RAG_` prefix). With a free Groq key, `RAG_GROQ_API_KEY=...` in `.env` makes
   Llama run on Groq's servers and answers much faster. Never commit `.env`. Do not
   create a key for me; I will add it myself if I want one.

7. **Run the unit tests** (they need no models, a few seconds):
   `<venv-python> -m pytest -q` — all tests must pass.

8. **Add the sample document:** `<venv-python> -m app.ingest data/sample.txt`
   (first run downloads the Hugging Face models, which can take several minutes).

9. **End-to-end check from the command line:**
   `<venv-python> -m app.ask "How many days of annual leave do employees get?" --quick`
   Expected: an answer saying **24 days**, label **SAFE**, and a list of sources.
   Then `<venv-python> -m app.ask "Who is the CEO?" --quick` should answer
   "I don't know" (the CEO is not in the document).

10. **Start the web app:**
    `<venv-python> -m streamlit run ui/streamlit_app.py`
    then open http://localhost:8501. If port 8501 is busy, add `--server.port 8502`.
    In the page, ask "How many days of annual leave do employees get?" and confirm
    a Safe answer with sources appears. Leave the app running and tell me the URL.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Is Ollama running with 'llama3.2:3b' pulled?" | Start Ollama, run `ollama pull llama3.2:3b` |
| "The document store could not be read" / hnsw segment error | Stop all running copies of the app, start it again; if it repeats, delete the `data/chroma` folder and run step 8 again |
| Do not ingest from a terminal while the web app is running | ChromaDB can get confused by two processes; stop the app first, or upload through the web page |
| Very slow answers (a minute or more) | Normal on a weak CPU; close other programs, or use a Groq key (step 6) |
| Out of memory / the PC freezes | Needs about 8 GB RAM; close browsers and other apps |
| `pip` builds something from source and fails | Wrong Python version; recreate `.venv` with Python 3.11 |
| Model download fails | Check the internet connection and run the step again; downloads resume |

## When you are done

Report to me: the Python and Ollama versions used, whether all tests passed, the
answers from step 9, the URL of the running app, and anything you had to change or
could not fix.
