"""Fast tests that need no models: text helpers, fusion, scoring, judge parsing."""

from app import score
from app.detectors.judge import parse_verdicts
from app.generate import is_abstention
from app.retrieve import reciprocal_rank_fusion
from app.text import chunk_words, sentence_windows, split_sentences, strip_citations, tokenize


# region Text
def test_chunks_overlap_and_cover_everything():
    text = " ".join(str(i) for i in range(25))
    chunks = chunk_words(text, size=10, overlap=2)
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]
    assert chunks[-1].split()[-1] == "24"


def test_empty_text_gives_no_chunks():
    assert chunk_words("   ", size=10, overlap=2) == []


def test_split_keeps_citation_with_its_sentence():
    answer = "Leave is 24 days [1]. Sick leave is 10 days. [2] Laptops last four years [3]."
    texts = [t for _, _, t in split_sentences(answer)]
    assert texts == ["Leave is 24 days [1].", "Sick leave is 10 days. [2]", "Laptops last four years [3]."]


def test_split_offsets_point_into_the_answer():
    answer = "First one [1]. Second one [2]."
    for start, end, text in split_sentences(answer):
        assert answer[start:end].strip() == text


def test_strip_citations():
    assert strip_citations("Leave is 24 days [1, 2].") == "Leave is 24 days."


def test_long_window_without_sentences_is_cut_by_words():
    resume_like = " ".join(f"skill{i}" for i in range(400))   # no full stops at all
    windows = sentence_windows(resume_like, size=3)
    assert len(windows) > 1 and all(len(w.split()) <= 100 for w in windows)


def test_abstention_detected():
    assert is_abstention("I don't know.")
    assert is_abstention("There is no information provided in the passages about the CEO.")
    assert is_abstention("Unfortunately, the passage does not mention the cost of the Carrier Two.")
    assert not is_abstention("The answer is 24 days [1].")
    assert not is_abstention("The company does not reimburse traffic fines [3].")
# endregion


# region Retrieval
def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("Carrier-Two lifts 900 KG!") == ["carrier", "two", "lifts", "900", "kg"]


def test_fusion_prefers_documents_found_by_both_searches():
    vector = ["a", "b", "c"]
    keyword = ["c", "d", "a"]
    fused = reciprocal_rank_fusion([vector, keyword])
    assert fused[:2] == ["a", "c"]          # in both lists
    assert set(fused) == {"a", "b", "c", "d"}
# endregion


# region Scoring
def test_aggregate_modes():
    risks = [0.0, 0.2, 1.0]
    assert score.aggregate(risks, "max") == 1.0
    assert abs(score.aggregate(risks, "mean") - 0.4) < 1e-9
    assert abs(score.aggregate(risks, "blend") - 0.7) < 1e-9
    assert score.aggregate([], "max") == 0.0


def test_combine_renormalises_over_methods_that_ran():
    weights = {"nli": 0.5, "consistency": 0.3, "judge": 0.2}
    assert abs(score.combine({"nli": 1.0, "consistency": 0.0, "judge": 0.0}, weights) - 0.5) < 1e-9
    # Only two methods ran: 0.5 and 0.3 become 0.625 and 0.375.
    assert abs(score.combine({"nli": 1.0, "consistency": 0.0}, weights) - 0.625) < 1e-9


def test_default_weights_are_the_proposal_formula():
    risks = {"nli": 1.0, "consistency": 0.5, "judge": 0.0, "retrieval": 1.0}
    assert abs(score.combine(risks, score.DEFAULT_WEIGHTS) - 0.65) < 1e-9   # 0.5*1 + 0.3*0.5 + 0.2*0


def test_labels_follow_thresholds():
    t = {"check": 0.3, "risky": 0.6}
    assert [score.label_for(r, t) for r in (0.1, 0.3, 0.59, 0.6, 0.9)] == \
        ["Safe", "Check", "Check", "Risky", "Risky"]
# endregion


# region Judge
def test_judge_reply_parsing():
    assert parse_verdicts('{"verdicts": ["yes", "no"]}', 2) == [0.0, 1.0]
    assert parse_verdicts('{"verdicts": [true, false, "maybe"]}', 3) == [0.0, 1.0, 0.5]
    assert parse_verdicts("1. yes 2. no", 2) == [0.0, 1.0]         # not JSON at all
    assert parse_verdicts('{"verdicts": ["yes"]}', 3) == [0.0, 0.5, 0.5]   # too few verdicts
# endregion
