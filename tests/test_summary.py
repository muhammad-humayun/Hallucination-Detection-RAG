"""Summary requests ("Summarize this document"), error hints and speed (no models needed)."""

from app import agent, ask, detectors, router, verify
from app.detectors.common import MethodResult


# region Fakes
class FakeCollection:
    """Looks like a Chroma collection: get() returns ids, documents and metadatas."""

    def __init__(self, pages: dict[str, int], source: str = "doc.txt"):
        self.ids, self.documents, self.metadatas = [], [], []
        for page, count in pages.items():
            for i in range(count):
                self.ids.append(f"{source}-p{page}-c{i}")
                self.documents.append(f"page {page} chunk {i}")
                self.metadatas.append({"source": source, "page": page})

    def get(self, include=None):
        return {"ids": self.ids, "documents": self.documents, "metadatas": self.metadatas}


def no_rewrite(question, history):
    raise AssertionError("a summary request must not be rewritten")
# endregion


# region Chat memory does not touch summary requests
def test_summary_request_is_not_rewritten_after_other_questions(monkeypatch):
    monkeypatch.setattr(agent.gen, "standalone_question", no_rewrite)
    state = {"question": "Summarize this document", "history": [("How many leave days?", "24 days.")]}
    result = agent.condense_node(state)
    assert result["standalone"] == "Summarize this document"
    assert result["query"] == "Summarize this document"


def test_plain_rag_does_not_rewrite_summary_requests(monkeypatch):
    monkeypatch.setattr(ask, "standalone_question", no_rewrite)
    monkeypatch.setattr(ask, "find_passages", lambda q: [])
    monkeypatch.setattr(ask, "stream_answer", lambda q, p: iter(["An overview."]))
    result = ask.answer_question("Summarize this document", check=False, log=False,
                                 history=[("How many leave days?", "24 days.")])
    assert result["standalone"] == "Summarize this document"
# endregion


# region Overview passages
def test_short_file_gives_all_its_chunks(monkeypatch):
    monkeypatch.setattr(router, "get_collection", lambda name=None: FakeCollection({1: 5}))
    texts = [p.text for p in router.overview_passages()]
    assert texts == [f"page 1 chunk {i}" for i in range(5)]   # not only the first chunk


def test_long_file_gives_page_starts_spread_over_it(monkeypatch):
    pages = {page: 3 for page in range(1, 31)}
    monkeypatch.setattr(router, "get_collection", lambda name=None: FakeCollection(pages))
    passages = router.overview_passages()
    assert len(passages) == router.OVERVIEW_PAGES
    assert all(p.text.endswith("chunk 0") for p in passages)
    assert passages[0].page == 1 and passages[-1].page > 25   # the end is covered too


def test_chunks_are_in_reading_order(monkeypatch):
    collection = FakeCollection({1: 12})
    collection.ids.reverse(), collection.documents.reverse(), collection.metadatas.reverse()
    monkeypatch.setattr(router, "get_collection", lambda name=None: collection)
    numbers = [int(p.text.split()[-1]) for p in router.overview_passages()]
    assert numbers == sorted(numbers)
    assert router.chunk_number("notes.pdf-p3-c12") == 12
# endregion


# region A summary that names a missing topic is not a refusal
SUMMARY = ("This document is an employee handbook for Northwind Robotics. "
           "It does not provide detailed information on salaries.")


def test_summary_is_checked_not_marked_abstained(monkeypatch):
    monkeypatch.setattr(verify.detectors, "run_methods", lambda inp, methods: {})
    result = verify.verify_texts("Summarize this document", SUMMARY, ["text"], ["nli"], overview=True)
    assert result.label != "Abstained"


def test_summary_that_says_i_dont_know_is_still_abstained():
    result = verify.verify_texts("Summarize", "I don't know.", ["text"], ["nli"], overview=True)
    assert result.label == "Abstained"


def test_normal_answers_keep_the_old_refusal_rule():
    refusal = "There is no information in the passages about the CEO."
    assert verify.verify_texts("Who is the CEO?", refusal, ["text"], ["nli"]).label == "Abstained"
# endregion


# region Error hints
def test_database_errors_do_not_blame_ollama():
    hint = ask.error_hint(RuntimeError("Error creating hnsw segment reader: Nothing found on disk"))
    assert "document store" in hint
    assert "Ollama" not in hint


def test_connection_errors_point_to_ollama(monkeypatch):
    monkeypatch.setattr(ask.settings, "groq_api_key", "")
    assert "Ollama" in ask.error_hint(ConnectionError("connection refused"))


def test_other_errors_get_a_general_hint(monkeypatch):
    monkeypatch.setattr(ask.settings, "groq_api_key", "")
    assert "Ollama" not in ask.error_hint(ValueError("something else"))
# endregion


# region Speed: skip methods with weight 0, run the LLM methods alongside NLI
WEIGHTS = {"nli": 0.7, "retrieval": 0.1, "consistency": 0.0, "judge": 0.2}
THRESHOLDS = {"check": 0.26, "risky": 0.69}
RISKS = {"nli": 0.4, "retrieval": 0.1, "consistency": 0.9, "judge": 1.0}


def fake_methods(monkeypatch, called, fail=()):
    def make(name):
        def run(inp):
            called.append(name)
            if name in fail:
                raise RuntimeError("broken")
            return MethodResult(name, [RISKS[name]] * len(inp.sentences), ["note"] * len(inp.sentences))
        return run
    monkeypatch.setattr(detectors, "METHODS", {name: make(name) for name in RISKS})


def test_method_with_weight_zero_is_not_run_and_score_is_the_same(monkeypatch):
    called = []
    fake_methods(monkeypatch, called)
    monkeypatch.setattr(verify.score, "load_profile", lambda methods: (WEIGHTS, THRESHOLDS))
    result = verify.verify_texts("q", "One claim here.", ["text"], list(WEIGHTS))
    assert "consistency" not in called
    assert result.skipped == ["consistency"]
    expected = round(verify.score.combine(RISKS, WEIGHTS), 3)   # with consistency included
    assert result.risk == expected


def test_judge_runs_but_does_not_change_the_score(monkeypatch):
    called = []
    monkeypatch.setitem(RISKS, "lettuce", 0.0)
    fake_methods(monkeypatch, called)
    weights = {"lettuce": 0.9, "nli": 0.1, "judge": 0.0}
    monkeypatch.setattr(verify.score, "load_profile", lambda methods: (weights, THRESHOLDS))
    result = verify.verify_texts("q", "One claim here.", ["text"], ["nli", "lettuce", "judge"])
    assert "judge" in called and result.skipped == []
    assert result.weights["judge"] == 0.0
    assert result.risk == round(0.9 * 0.0 + 0.1 * RISKS["nli"], 3)   # judge's 1.0 is not counted


def test_methods_keep_their_order_and_failures_are_skipped(monkeypatch):
    called = []
    fake_methods(monkeypatch, called, fail=("retrieval",))
    inp = detectors.CheckInput(question="q", answer="a", spans=[(0, 1)], sentences=["a"], contexts=["c"])
    results = detectors.run_methods(inp, ["judge", "nli", "retrieval", "consistency"])
    assert list(results) == ["judge", "nli", "consistency"]
    assert sorted(called) == ["consistency", "judge", "nli", "retrieval"]
# endregion
