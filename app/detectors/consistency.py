"""Method 2: self-consistency (SelfCheckGPT style).

A model that KNOWS the answer says the same thing every time.
A model that is GUESSING says something different each time.

So we ask Llama the same question again a few times with randomness on, and let
the NLI model compare each new answer with the original sentence:

    risk = contradiction / (contradiction + entailment), averaged over new answers

"Neutral" is ignored: a shorter new answer is not a sign of guessing.
A new answer that says "I don't know" counts as full risk.
"""

from app import generate as gen
from app.config import settings
from app.detectors.common import CheckInput, MethodResult
from app.detectors.nli import entail_contra
from app.text import strip_citations


# region Method
def sample_answers(question: str, contexts: list[str], n: int) -> list[str]:
    """Ask the same question n more times."""
    answers = []
    for number in range(1, n + 1):
        answer = gen.generate_from_texts(question, contexts,
                                         temperature=settings.consistency_temperature, seed=number)
        answers.append(strip_citations(answer))
    return answers


def sentence_risk(pairs: list[tuple[float, float]], abstained: int) -> float:
    """pairs = (entailment, contradiction) of each usable new answer."""
    risks = []
    for entail, contra in pairs:
        if entail + contra > 0:
            risks.append(contra / (contra + entail))
        else:
            risks.append(0.5)
    for _ in range(abstained):
        risks.append(1.0)

    if not risks:
        return 0.5
    return sum(risks) / len(risks)


def run(inp: CheckInput) -> MethodResult:
    samples = sample_answers(inp.question, inp.contexts, settings.consistency_samples)
    usable = []
    for sample in samples:
        if sample and not gen.is_abstention(sample):
            usable.append(sample)
    abstained = len(samples) - len(usable)

    # Compare every sentence with every usable new answer.
    nli_pairs = []
    for sentence in inp.sentences:
        for sample in usable:
            nli_pairs.append((sample, sentence))
    scores = entail_contra(nli_pairs)

    risks = []
    notes = []
    all_pairs = []
    for i in range(len(inp.sentences)):
        start = i * len(usable)
        pairs = scores[start:start + len(usable)]
        risks.append(round(sentence_risk(pairs, abstained), 3))

        agree = 0
        rounded = []
        for entail, contra in pairs:
            if entail > contra:
                agree += 1
            rounded.append((round(entail, 4), round(contra, 4)))
        notes.append(f"{agree}/{len(samples)} samples agree")
        all_pairs.append(rounded)

    extra = {"samples": samples, "abstained": abstained, "pairs": all_pairs}
    return MethodResult("consistency", risks, notes, extra=extra)
# endregion
