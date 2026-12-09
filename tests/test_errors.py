"""The error analysis logic (no models needed)."""

from eval import errors


# region Data
def make_rows():
    test_rows = [
        {"id": "a", "dataset": "own", "label": 1, "methods": {"nli": {"sentence_risks": [0.1, 0.2]}}},
        {"id": "b", "dataset": "own", "label": 0, "methods": {"nli": {"sentence_risks": [0.9]}}},
        {"id": "c", "dataset": "hotpot", "label": 1, "methods": {"nli": {"sentence_risks": [0.8]}}},
    ]
    examples = {
        "a": {"question": "qa", "answer": "One. Two.", "contexts": ["x"], "planted": True},
        "b": {"question": "qb", "answer": "One.", "contexts": ["x"]},
        "c": {"question": "qc", "answer": "One.", "contexts": ["x"], "gold": "g"},
    }
    systems = {
        "NLI": {"scores": [0.2, 0.9, 0.8], "threshold": 0.5},
        "Judge": {"scores": [0.5, 0.0, 1.0], "threshold": 0.5},
    }
    return errors.build_rows(test_rows, examples, systems)
# endregion


# region Tests
def test_mistake_types():
    assert errors.mistake_type(1, False) == "Missed"
    assert errors.mistake_type(0, True) == "False alarm"
    assert errors.mistake_type(1, True) is None
    assert errors.mistake_type(0, False) is None


def test_rows_show_which_system_was_wrong():
    rows = make_rows()
    assert [r["verdicts"]["NLI"]["mistake"] for r in rows] == ["Missed", "False alarm", None]
    assert errors.who_was_right(rows[0]) == (["Judge"], ["NLI"])   # a score equal to the threshold is flagged
    assert [s["risks"]["nli"] for s in rows[0]["sentences"]] == [0.1, 0.2]
    assert rows[0]["planted"] and rows[2]["gold"] == "g"


def test_filters_and_summary():
    rows = make_rows()
    assert [r["id"] for r in errors.mistakes_of(rows, "NLI")] == ["a", "b"]
    assert [r["id"] for r in errors.mistakes_of(rows, "NLI", kind="Missed")] == ["a"]
    assert errors.mistakes_of(rows, "NLI", dataset="hotpot") == []
    assert errors.summary(rows, "NLI")[1] == {"Dataset": "own", "Test answers": 2, "Correct": 0,
                                              "Missed": 1, "False alarm": 1}


def test_files_and_reviews(tmp_path):
    rows = make_rows()
    errors.save_rows(rows, tmp_path / "e.json")
    assert errors.load_rows(tmp_path / "e.json") == rows
    assert errors.load_rows(tmp_path / "missing.json") == []

    path = tmp_path / "r.json"
    errors.save_review("NLI", "a", "The label is wrong", " see page 2 ", path)
    errors.save_review("Judge", "a", "Other", "", path)            # kept apart from the NLI review
    reviews = errors.load_reviews(path)
    assert reviews["NLI | a"] == {"reason": "The label is wrong", "note": "see page 2"}
    counts = errors.reason_counts(errors.mistakes_of(rows, "NLI"), "NLI", reviews)
    assert counts == {"The label is wrong": 1, "Not reviewed": 1}
# endregion
