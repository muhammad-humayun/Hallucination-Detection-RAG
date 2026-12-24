"""Web UI for the self-checking RAG assistant.

Run from the project folder:  streamlit run ui/streamlit_app.py
"""

import html
import json
import sys
from pathlib import Path

# region Start with plain "python" too
# A Streamlit page must be started with "streamlit run". If this file is run
# with plain python (for example VS Code's Run button), start it the right way.
# This comes before "import streamlit", so the slow import is not done twice.
if __name__ == "__main__" and "streamlit" not in sys.modules:
    import subprocess

    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())]))
# endregion

import streamlit as st  # noqa: E402

# region Setup
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # so "import app..." works under streamlit

from app import logs, warmup  # noqa: E402
from app.ask import answer_question, error_hint, stream_question  # noqa: E402
from app.config import DOCS_DIR, settings  # noqa: E402
from app.detectors import TITLES  # noqa: E402
from app.ingest import UnreadableFile, get_collection, ingest_file  # noqa: E402
from ui.error_page import show_page  # noqa: E402

RESULTS_DIR = ROOT / "eval" / "results"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

BADGES = {
    "Safe": ("Safe", "#1a7f37"),
    "Check": ("Check", "#b26a00"),
    "Risky": ("Risky", "#c62828"),
    "Abstained": ("Abstained (no answer in the documents)", "#57606a"),
}
HIGHLIGHT = {
    "Risky": "background:rgba(229,57,53,.22);border-bottom:2px solid #e53935;border-radius:3px;padding:1px 2px",
    "Check": "background:rgba(255,167,38,.25);border-bottom:2px solid #fb8c00;border-radius:3px;padding:1px 2px",
}

st.set_page_config(page_title="Self-Checking RAG", page_icon="🔎", layout="wide")
st.session_state.setdefault("history", [])
st.session_state.setdefault("waiting", [])   # questions that are not answered yet
st.session_state.setdefault("compare_result", None)
# endregion


# region Helpers
def stored_sources() -> dict[str, int]:
    """Document name -> number of chunks."""
    counts: dict[str, int] = {}
    data = get_collection().get(include=["metadatas"])
    for info in data["metadatas"]:
        name = info["source"]
        counts[name] = counts.get(name, 0) + 1
    return counts


def answer_html(result: dict) -> str:
    """The answer as HTML: Risky sentences in red, Check sentences in amber."""
    v = result["verification"]
    if v is None or not v.sentences:
        return html.escape(result["answer"])

    answer = result["answer"]
    parts = []
    shown = 0
    for sentence in v.sentences:
        parts.append(html.escape(answer[shown:sentence.start]))   # text that makes no claim
        text = html.escape(answer[sentence.start:sentence.end].rstrip())
        spaces = answer[sentence.start:sentence.end][len(answer[sentence.start:sentence.end].rstrip()):]
        shown = sentence.end
        if sentence.level in HIGHLIGHT:
            # The reason is shown when the mouse is over the sentence.
            reasons = []
            for method, note in sentence.notes.items():
                reasons.append(f"{TITLES[method]}: {note}")
            why = f"{sentence.level}: sentence score {sentence.risk:.2f}. " + "; ".join(reasons)
            text = f'<span style="{HIGHLIGHT[sentence.level]}" title="{html.escape(why)}">{text}</span>'
        parts.append(text + spaces)
    parts.append(html.escape(answer[shown:]))
    return "".join(parts).replace("\n", "<br>")


def badge(label: str) -> str:
    text, colour = BADGES[label]
    return (f'<span style="background:{colour};color:#fff;padding:3px 10px;border-radius:12px;'
            f'font-size:0.85rem;font-weight:600">{text}</span>')


@st.fragment(run_every=2)
def loading_status() -> None:
    """A small line under the title while the models load. Runs again every 2 seconds."""
    if warmup.ready():
        return
    st.caption(f"⏳ {warmup.status()}... You can already look around or type a question.")


def wait_for_models() -> None:
    if not warmup.ready():
        with st.spinner("Waiting for the models to finish loading..."):
            warmup.wait()


def error_result(question: str, exc: Exception) -> dict:
    # region The hint names the real problem (see app/ask.py error_hint)
    return {"question": question, "error": f"Could not answer: {exc}. {error_hint(exc)}"}
    # endregion


def run(question: str, check: bool, deep: bool, history=None) -> dict:
    try:
        wait_for_models()
        return answer_question(question, check=check, deep=deep, history=history)
    except Exception as exc:
        return error_result(question, exc)


STATUS = {"condense": "Searching the documents...", "retrieve": "Writing the answer...",
          "generate": "Checking the answer...", "rewrite": "Answer failed the check. Trying again...",
          "verify": "", "abstain": ""}


def run_streaming(question: str, check: bool, deep: bool, history) -> dict:
    """Show the answer word by word while it is written, then return the full result."""
    text_box, status_box = st.empty(), st.empty()
    status_box.caption("Understanding the question...")
    text, result = "", None
    try:
        wait_for_models()
        for kind, value in stream_question(question, check=check, deep=deep, history=history):
            if kind == "token":
                text += value
                text_box.markdown(text + "▌")
            elif kind == "node":
                if value == "rewrite":
                    text = ""
                    text_box.empty()
                if STATUS.get(value):
                    status_box.caption(STATUS[value])
            else:
                result = value
    except Exception as exc:
        result = error_result(question, exc)
    text_box.empty()
    status_box.empty()
    return result


def chat_memory() -> list[tuple[str, str]]:
    """Earlier (question, answer) pairs of this chat."""
    pairs = []
    for turn in st.session_state.history:
        if turn.get("error"):
            continue
        question = turn.get("standalone", turn["question"])
        pairs.append((question, turn["answer"]))
    return pairs


def show_score(v) -> None:
    """The coloured label, the score and the details behind it."""
    st.markdown(f"{badge(v.label)}&nbsp;&nbsp;Hallucination score: <b>{v.risk:.2f}</b> "
                f"<span style='opacity:.65'>(0 = supported, 1 = hallucinated)</span>",
                unsafe_allow_html=True)
    st.progress(min(max(v.risk, 0.0), 1.0))

    method_rows = []
    for method, risk in v.method_risks.items():
        method_rows.append({"Method": TITLES[method], "Risk": risk, "Weight": v.weights.get(method, 0),
                            "Seconds": v.method_seconds.get(method, 0)})
    sentence_rows = []
    for sentence in v.sentences:
        row = {"Sentence": sentence.text, "Level": sentence.level, "Score": sentence.risk}
        for method, risk in sentence.method_risks.items():
            row[TITLES[method]] = risk
        sentence_rows.append(row)

    with st.expander("How the score was made"):
        risk_bar = st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")
        st.dataframe(method_rows, hide_index=True, width="stretch", column_config={"Risk": risk_bar})
        st.caption(f"Score = weighted average of the method risks. "
                   f"Check from {v.thresholds['check']:.2f}, Risky from {v.thresholds['risky']:.2f}.")
        # region Say which methods were skipped to save time
        skipped = getattr(v, "skipped", [])
        if skipped:
            names = ", ".join(TITLES[m] for m in skipped)
            st.caption(f"Not run, because its weight is 0 and it cannot change the score: {names}.")
        # endregion
        if v.label == "Check" and v.risk < v.thresholds["check"]:
            st.caption("Check instead of Safe: the score is low, but NLI is almost certain "
                       "that a sentence is not supported by the passages.")
        shown_only = [TITLES[m] for m in v.method_risks if v.weights.get(m, 0) == 0]
        if shown_only:
            st.caption(f"Shown for information, not counted in the score: {', '.join(shown_only)}.")
        st.dataframe(sentence_rows, hide_index=True, width="stretch")


def show_attempts(result: dict) -> None:
    """What happened when the assistant had to try again."""
    steps = result.get("steps", [])
    retries = result.get("retries", 0)
    if len(steps) <= 1 and not result.get("gave_up"):
        return
    if result.get("gave_up"):
        st.warning(f"No supported answer after {retries} retries, so the assistant abstained.")
    else:
        word = "retry" if retries == 1 else "retries"
        st.info(f"The first answer failed the check. Corrected after {retries} {word}.")
    with st.expander(f"Attempts ({len(steps)})"):
        for step in steps:
            st.markdown(f"**Attempt {step['attempt']}** · {step['label']} · score {step['risk']:.2f} · "
                        f"search query: *{html.escape(step['query'])}*")
            st.caption(step["answer"])
            for text in step["flagged"]:
                st.markdown(f'<span style="{HIGHLIGHT["Risky"]}">{html.escape(text)}</span>',
                            unsafe_allow_html=True)


def show_sources(passages) -> None:
    with st.expander(f"Sources ({len(passages)})"):
        for number, p in enumerate(passages, start=1):
            st.markdown(f"**[{number}] {p.source}, page {p.page}** · relevance {p.relevance:.2f} · "
                        f"similarity {p.score:.2f} · found by {p.found_by} search")
            st.caption(p.text)


def show_result(result: dict) -> None:
    """One complete answer: text, score, retries, sources and times."""
    if result.get("error"):
        st.error(result["error"])
        return
    if result.get("standalone", result["question"]) != result["question"]:
        st.caption(f"Understood as: {result['standalone']}")
    st.markdown(answer_html(result), unsafe_allow_html=True)

    v = result["verification"]
    if result.get("mode") == "chat":
        return   # small talk: nothing to check
    if v is None:
        st.caption("Plain RAG: this answer was not checked.")
    elif v.label == "Abstained":
        st.markdown(badge("Abstained"), unsafe_allow_html=True)
    else:
        show_score(v)

    show_attempts(result)
    show_sources(result["passages"])
    seconds = result["seconds"]
    st.caption(f"Retrieve {seconds['retrieve']}s · generate {seconds['generate']}s · verify {seconds['verify']}s")
# endregion


# region Sidebar
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Add PDF or text files", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if uploads and st.button("Add to knowledge base", type="primary"):
        wait_for_models()
        collection = get_collection()
        for up in uploads:
            path = DOCS_DIR / Path(up.name).name
            path.write_bytes(up.getvalue())
            try:
                with st.spinner(f"Reading {path.name}..."):
                    count = ingest_file(path, collection)
                st.success(f"{path.name}: {count} chunks")
            except UnreadableFile as problem:
                path.unlink(missing_ok=True)
                st.error(str(problem))

    sources = stored_sources()
    if sources:
        for name, count in sorted(sources.items()):
            st.markdown(f"- {name} ({count} chunks)")
        if st.button("Remove all documents"):
            get_collection(reset=True)
            st.rerun()
    else:
        st.info("No documents yet. Upload one to start.")

    st.header("Settings")
    check = st.toggle("Check answers (self-checking RAG)", value=True,
                      help="On = give each answer a hallucination score. Off = plain RAG.")
    st.caption("Score: LettuceDetect, with NLI to break ties (the rule from our paper).")
    deep = st.toggle("Also show the LLM judge (experimental)", value=False, disabled=not check,
                     help="Asks the LLM to judge each sentence too. Slower. Shown for "
                          "information only: in our paper it was close to guessing "
                          "(AUROC 0.565), so it does not change the score.")
    settings.auto_correct = st.toggle("Auto-correct (extra)", value=False, disabled=not check,
                                      help="Retry a Risky answer up to "
                                           f"{settings.max_retries} times, then say I don't know.")
    st.caption(f"LLM: {settings.llm_name}")
    if st.button("Clear chat (also clears memory)"):
        st.session_state.history = []
        st.session_state.waiting = []
        st.rerun()
# endregion


st.title("Self-Checking RAG Assistant")
warmup.start()
if not warmup.ready():
    loading_status()
for problem in warmup.errors():
    st.warning(problem)
tab_names = ["Chat", "Compare", "Results", "Error analysis", "History"]
tab_chat, tab_compare, tab_results, tab_errors, tab_history = st.tabs(tab_names)

# region Chat
with tab_chat:
    st.caption("Answers come only from your documents. Each answer gets a hallucination score; "
               "risky sentences are highlighted in red. Follow-up questions remember the conversation.")
    messages = st.container()   # the conversation, above the input box
    question = st.chat_input("Ask a question about your documents")
    if question:
        st.session_state.waiting.append(question)

    with messages:
        for turn in st.session_state.history:
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                show_result(turn)

        # A question leaves the waiting list only when its answer is saved. If the
        # page refreshes in the middle (for example a setting was clicked), it is asked again.
        while st.session_state.waiting:
            question = st.session_state.waiting[0]
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                result = run_streaming(question, check, deep and check, chat_memory())
                show_result(result)
            st.session_state.history.append(result)
            st.session_state.waiting.pop(0)
# endregion

# region Compare
with tab_compare:
    st.caption("Ask one question and see plain RAG next to self-checking RAG.")
    with st.form("compare_form"):
        q = st.text_input("Question")
        go = st.form_submit_button("Compare", type="primary")
    if go and q.strip():
        with st.spinner("Running both pipelines..."):
            st.session_state.compare_result = (run(q, False, False), run(q, True, deep))
    if st.session_state.compare_result:
        plain, checked = st.session_state.compare_result
        left, right = st.columns(2)
        with left:
            st.subheader("Plain RAG")
            show_result(plain)
        with right:
            st.subheader("Self-checking RAG")
            show_result(checked)
# endregion

# region Results
with tab_results:
    metrics_file = RESULTS_DIR / "metrics.json"
    if not metrics_file.exists():
        st.info("No evaluation results yet. Run `python -m eval.report` after the evaluation.")
    else:
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        st.caption(f"{m['n_scored']} labelled answers: {m['n_validation']} used to tune the weights, "
                   f"{m['n_test']} used to measure. Numbers below are on the test half.")
        st.subheader("Detector quality")
        st.dataframe(
            [{"Method": name, "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"],
              "AUROC": r["auroc"], "Threshold": r["threshold"]} for name, r in m["test_table"].items()],
            hide_index=True, width="stretch",
        )
        c1, c2 = st.columns(2)
        for col, name in ((c1, "f1.png"), (c2, "roc.png"), (c1, "time.png"), (c2, "distribution.png")):
            if (RESULTS_DIR / name).exists():
                col.image(str(RESULTS_DIR / name))
        st.subheader("AUROC by dataset")
        st.dataframe([{"Dataset": ds} | r for ds, r in m["auroc_by_dataset"].items()],
                     hide_index=True, width="stretch")
        if "pipeline_comparison" in m:
            st.subheader("Plain RAG vs self-checking RAG (own question set)")
            pc = m["pipeline_comparison"]
            st.dataframe([{"Pipeline": k} | v for k, v in pc["pipelines"].items()],
                         hide_index=True, width="stretch")
            st.caption(f"{pc['questions']} questions, {pc['answerable']} of them answerable from the "
                       f"document. Retries used: {pc['retries_used']}.")
# endregion

# region Error analysis
with tab_errors:
    show_page()
# endregion

# region History
with tab_history:
    rows = logs.read_logs(200)
    if not rows:
        st.info("No questions logged yet.")
    else:
        st.caption(f"Last {len(rows)} questions, newest first (saved in data/logs.db).")
        st.dataframe(
            [{"Time": r["asked_at"], "Mode": r["mode"], "Question": r["question"], "Label": r["label"],
              "Score": r["risk"], "Retries": r["retries"], "Seconds": r["seconds"], "Answer": r["answer"]}
             for r in rows],
            hide_index=True, width="stretch",
        )
# endregion
