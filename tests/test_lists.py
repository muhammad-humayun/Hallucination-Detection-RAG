"""List answers and question types."""

from app import generate, router, text, warmup


# region Lists
def claims(answer):
    return [item[3] for item in text.make_claims(text.split_sentences(answer))]


def test_list_numbers_are_not_claims():
    found = claims("Do this:\n1. First mix all of the flour and water together in one bowl.\n2. Bake.")
    assert found == ["First mix all of the flour and water together in one bowl.", "Do this: Bake."]


def test_short_items_get_the_line_above():
    assert claims("The two rules are:\n- Honesty\n- Fairness [1]") == [
        "The two rules are: Honesty", "The two rules are: Fairness"]


def test_line_above_is_forgotten_after_the_list():
    assert claims("The rules are:\n1. Honesty\nThat is all of them.")[-1] == "That is all of them."


def test_citation_only_line_is_skipped():
    assert claims("The sky is blue.\n[1]") == ["The sky is blue."]


def test_positions_point_at_the_right_text():
    answer = "The rules are:\n1. Honesty\n2. Fairness\nDone."
    for start, end, shown, claim in text.make_claims(text.split_sentences(answer)):
        assert answer[start:end].strip() == shown


def test_plain_sentences_stay_the_same():
    assert claims("It has 24 days. [1] They carry over 5 days.") == ["It has 24 days.", "They carry over 5 days."]
# endregion


# region Question types
def test_question_types():
    assert router.question_type("hi") == "greeting"
    assert router.question_type("What is this document about?") == "overview"
    assert router.question_type("What is the summary judgment rule?") == "question"


def test_spread_covers_the_whole_list():
    assert router.spread(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert router.spread([1, 2], 5) == [1, 2]
# endregion


# region Chat memory
def test_only_follow_ups_use_the_conversation():
    assert generate.needs_history("Who does the first one?")
    assert generate.needs_history("and for sick leave?")
    assert generate.needs_history("sick leave?")
    assert not generate.needs_history("What are the six principles of professional ethics?")
# endregion


# region Background loading
def test_a_failing_model_is_reported_not_raised(monkeypatch):
    def broken():
        raise RuntimeError("no model")

    monkeypatch.setattr(warmup, "STEPS", [("Loading X", broken)])
    monkeypatch.setitem(warmup._state, "errors", [])
    warmup._load_all()
    assert warmup.errors() == ["Loading X failed: no model"]
    assert warmup.ready()
# endregion
