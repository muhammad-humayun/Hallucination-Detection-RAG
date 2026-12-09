"""The agent's decisions, tested with fake retrieve / generate / verify (no models)."""

import pytest

from app import agent
from app.retrieve import Passage
from app.verify import SentenceCheck, Verification


# region Fakes
def safe():
    return Verification(label="Safe", risk=0.05)


def check():
    return Verification(label="Check", risk=0.45)


def risky(text="The moon is made of cheese."):
    sentence = SentenceCheck(text=text, start=0, end=len(text), risk=0.9, level="Risky")
    return Verification(label="Risky", risk=0.9, sentences=[sentence])


@pytest.fixture
def fake(monkeypatch):
    """Patch the pipeline; `calls` records what the agent did."""
    calls = {"queries": [], "rejected": [], "methods": [], "verdicts": []}

    def setup(verdicts):
        calls["verdicts"] = list(verdicts)
        monkeypatch.setattr(agent.settings, "auto_correct", True)
        monkeypatch.setattr(agent.router.ret, "retrieve",
                            lambda q: calls["queries"].append(q) or [Passage("text", "doc.txt", 1, 0.9)])
        monkeypatch.setattr(agent.gen, "generate",
                            lambda q, p, rejected=None: calls["rejected"].append(rejected) or "an answer")
        monkeypatch.setattr(agent.gen, "rewrite_query", lambda q: "rewritten " + q)
        monkeypatch.setattr(agent.ver, "verify",
                            lambda q, a, p, methods=None: calls["methods"].append(methods)
                            or calls["verdicts"].pop(0))
        return calls

    return setup
# endregion


# region Tests
def test_safe_answer_needs_no_retry(fake):
    calls = fake([safe()])
    result = agent.run_agent("q")
    assert result["retries"] == 0 and not result["gave_up"]
    assert result["verification"].label == "Safe"
    assert calls["queries"] == ["q"]


def test_check_answer_is_shown_without_retry(fake):
    fake([check()])
    result = agent.run_agent("q")
    assert result["retries"] == 0 and result["verification"].label == "Check"


def test_risky_answer_is_retried_with_rewritten_query_and_feedback(fake):
    calls = fake([risky(), safe()])
    result = agent.run_agent("q")
    assert result["retries"] == 1 and not result["gave_up"]
    assert calls["queries"] == ["q", "rewritten q"]
    assert calls["rejected"][1] == ["The moon is made of cheese."]
    assert [s["label"] for s in result["steps"]] == ["Risky", "Safe"]


def test_without_auto_correct_a_risky_answer_is_shown(fake, monkeypatch):
    calls = fake([risky()])
    monkeypatch.setattr(agent.settings, "auto_correct", False)
    result = agent.run_agent("q")
    assert result["verification"].label == "Risky" and result["answer"] == "an answer"
    assert result["retries"] == 0 and len(calls["queries"]) == 1


def test_gives_up_and_abstains_after_two_retries(fake):
    calls = fake([risky(), risky(), risky()])
    result = agent.run_agent("q")
    assert result["retries"] == 2 and result["gave_up"]
    assert len(calls["queries"]) == 3          # 1 try + 2 retries, never more
    assert result["answer"] == agent.FINAL_ABSTAIN
    assert result["verification"].label == "Abstained"


def test_model_abstention_ends_the_loop(fake):
    fake([Verification(label="Abstained", risk=0.0)])
    assert agent.run_agent("q")["retries"] == 0


def test_follow_up_question_is_resolved_with_chat_memory(fake, monkeypatch):
    calls = fake([safe()])
    seen = {}

    def resolve(question, history):
        seen["history"] = history
        return "How many sick days do employees get?"

    monkeypatch.setattr(agent.gen, "standalone_question", resolve)
    result = agent.run_agent("and sick days?", history=[("How many leave days?", "24 days.")])
    assert seen["history"] == [("How many leave days?", "24 days.")]
    assert calls["queries"] == ["How many sick days do employees get?"]   # searched with the full question
    assert result["question"] == "and sick days?"
    assert result["standalone"] == "How many sick days do employees get?"


def test_streaming_reports_steps_and_ends_with_the_result(fake):
    fake([risky(), safe()])
    events = list(agent.stream_agent("q"))
    nodes = [value for kind, value in events if kind == "node"]
    assert nodes == ["condense", "retrieve", "generate", "verify", "rewrite", "retrieve", "generate", "verify"]
    kind, result = events[-1]
    assert kind == "final" and result["retries"] == 1 and result["verification"].label == "Safe"


def test_deep_mode_adds_the_slow_methods(fake):
    calls = fake([safe(), safe()])
    agent.run_agent("q")
    agent.run_agent("q", deep=True)
    assert "consistency" not in calls["methods"][0] and "judge" not in calls["methods"][0]
    assert {"consistency", "judge"} <= set(calls["methods"][1])
# endregion
