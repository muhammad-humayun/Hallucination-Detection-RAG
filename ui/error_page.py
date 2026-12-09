"""The Error analysis tab: look at wrong predictions and explain them."""

import streamlit as st

from eval import errors

LABEL_NAMES = {0: "Supported", 1: "Hallucinated"}


# region One mistake
def show_verdicts(row: dict) -> None:
    table = []
    for name, verdict in row["verdicts"].items():
        table.append({
            "System": name,
            "Score": verdict["score"],
            "Flags from": verdict["threshold"],
            "Flagged": "Yes" if verdict["flagged"] else "No",
            "Result": verdict["mistake"] or "Correct",
        })
    st.dataframe(table, hide_index=True, width="stretch")


def show_sentences(row: dict) -> None:
    table = []
    for sentence in row["sentences"]:
        line = {"Sentence": sentence["text"]}
        line.update(sentence["risks"])
        table.append(line)
    st.caption("Risk of each sentence (0 = supported, 1 = hallucinated)")
    st.dataframe(table, hide_index=True, width="stretch")


def show_review_form(row: dict, system: str, reviews: dict) -> None:
    old = reviews.get(errors.review_key(system, row["id"]), {})
    old_reason = old.get("reason", "Not reviewed")
    with st.form(f"review_{system}_{row['id']}"):
        reason = st.selectbox("Why did it fail?", errors.REASONS, index=errors.REASONS.index(old_reason))
        note = st.text_area("Your explanation", value=old.get("note", ""))
        saved = st.form_submit_button("Save review")
    if saved:
        errors.save_review(system, row["id"], reason, note)
        st.toast("Review saved")


def show_mistake(row: dict, system: str, reviews: dict) -> None:
    verdict = row["verdicts"][system]
    st.markdown(f"#### {verdict['mistake']}")
    st.caption(f"{row['id']} · true label: {LABEL_NAMES[row['label']]} · "
               f"score {verdict['score']:.2f}, flags from {verdict['threshold']:.2f}")
    if row["planted"]:
        st.caption("This false answer was written by hand. It is not a real model answer.")
    if row["dataset"] == "hotpot":
        st.caption("This label comes from text matching, so check that it is right.")

    # st.text shows the text as it is, without treating it as formatting.
    st.markdown("**Question**")
    st.text(row["question"])
    st.markdown("**Answer**")
    st.text(row["answer"])
    if row["gold"]:
        st.markdown("**Expected answer**")
        st.text(row["gold"])

    right, wrong = errors.who_was_right(row)
    st.markdown("**Correct:** " + (", ".join(right) or "no system"))
    st.markdown("**Wrong:** " + ", ".join(wrong))

    with st.expander("Scores of all systems"):
        show_verdicts(row)
        show_sentences(row)
    with st.expander(f"Passages ({len(row['contexts'])})"):
        for number, text in enumerate(row["contexts"], start=1):
            st.markdown(f"**[{number}]**")
            st.text(text)
    show_review_form(row, system, reviews)
# endregion


# region Page
def show_page() -> None:
    rows = errors.load_rows()
    if not rows:
        st.info("No error list yet. Run `python -m eval.report` after the evaluation.")
        return

    st.caption("Only test answers are shown. Reviews are your own explanations; they do not change the numbers.")
    system_names = list(rows[0]["verdicts"])
    datasets = sorted({row["dataset"] for row in rows})

    left, middle, right = st.columns(3)
    system = left.selectbox("System", system_names, index=len(system_names) - 1)
    kind = middle.selectbox("Mistake", ["All", "Missed", "False alarm"])
    dataset = right.selectbox("Dataset", ["All"] + datasets)

    st.dataframe(errors.summary(rows, system), hide_index=True, width="stretch")

    mistakes = errors.mistakes_of(rows, system, kind, dataset)
    if not mistakes:
        st.success("No mistakes for this choice.")
        return

    reviews = errors.load_reviews()
    names = {row["id"]: f"{row['verdicts'][system]['mistake']}: {row['question'][:70]}" for row in mistakes}
    chosen_id = st.selectbox(f"Mistake to look at ({len(mistakes)})", list(names),
                             format_func=lambda example_id: names.get(example_id, example_id))
    for row in mistakes:
        if row["id"] == chosen_id:
            show_mistake(row, system, reviews)

    st.markdown("**Reasons chosen so far**")
    counts = errors.reason_counts(mistakes, system, errors.load_reviews())
    st.dataframe([{"Reason": reason, "Answers": count} for reason, count in counts.items()],
                 hide_index=True, width="stretch")
# endregion
