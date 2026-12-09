"""Shared types for the detection methods.

Every method gets the same input and returns the same output: one risk number
per answer sentence, where 0 = clearly supported and 1 = clearly hallucinated.
That common shape is what lets us compare the methods and mix them."""

from dataclasses import dataclass, field


# region Types
@dataclass
class CheckInput:
    question: str
    answer: str                             # the raw answer, citations included
    spans: list[tuple[int, int]]            # character range of each sentence in `answer`
    sentences: list[str]                    # the sentences, citations removed
    contexts: list[str]                     # passage texts the answer should be based on
    relevance: list[float] | None = None    # re-ranker score of each passage, if known


@dataclass
class MethodResult:
    name: str
    sentence_risks: list[float]             # one value per sentence, 0..1
    notes: list[str] = field(default_factory=list)   # short reason per sentence
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)
# endregion
