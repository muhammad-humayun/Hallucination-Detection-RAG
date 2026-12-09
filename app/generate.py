"""Ask the local Llama model (through LangChain + Ollama) to answer from passages.

A LangChain "chain" is three steps joined with the | operator:
    prompt template  ->  chat model  ->  output parser
"""

import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.config import settings

ABSTAIN = "I don't know"

# region Prompts
STRICT_SYSTEM = f"""You answer questions using ONLY the numbered passages you are given.
Rules:
- Every sentence must be backed by a passage. Cite it like [1] or [2] at the end of the sentence.
- Do not use outside knowledge and do not guess.
- If the passages do not contain the answer, reply exactly: {ABSTAIN}
- Keep the answer short: one to four sentences."""

# "Plain" RAG without the abstain rule. Used in the evaluation to see what the
# model does when nothing stops it from guessing.
LOOSE_SYSTEM = """You are a helpful assistant. Answer the question in one to three sentences.
Use the numbered passages to help you."""

# For questions about the whole document ("summarize it").
OVERVIEW_SYSTEM = """The numbered passages are parts taken from across one or more documents.
Use ONLY these passages to say what the documents cover. Name the main topics and cite them like [1].
You see only parts, so never say what the documents do not contain.
Do not add outside knowledge. Keep it short: one to five sentences or points."""

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "{system}"),
    ("human", "{feedback}Passages:\n{passages}\n\nQuestion: {question}\nAnswer:"),
])

REWRITE_SYSTEM = """You rewrite a user's question into a better search query for a document search engine.
Keep the same meaning, use the key nouns, drop filler words. Reply with the query only, on one line."""

CONDENSE_SYSTEM = """You are given a conversation and a follow-up question.
Rewrite the follow-up as ONE standalone question that can be understood without the conversation:
replace words like "it", "he", "they", "that" with what they refer to.
If the follow-up is already standalone, return it unchanged.
Reply with the question only, on one line. Do not answer it."""

CHAT_PROMPT = ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{user}")])
# endregion


# region Model
def llm(temperature: float = 0.0, json_mode: bool = False, seed: int | None = None):
    """Return the chat model: Groq (cloud) if a key is set, else local Ollama."""
    if settings.groq_api_key:
        return groq_model(temperature, json_mode, seed)

    answer_format = "json" if json_mode else None
    return ChatOllama(
        model=settings.llm_model,
        temperature=temperature,
        seed=seed,
        num_predict=settings.num_predict,
        format=answer_format,
        keep_alive=settings.keep_alive,
    )


def groq_model(temperature: float, json_mode: bool, seed: int | None):
    from langchain_groq import ChatGroq

    extra = {}
    if seed is not None:
        extra["seed"] = seed
    if json_mode:
        extra["response_format"] = {"type": "json_object"}
    return ChatGroq(model=settings.groq_model, temperature=temperature,
                    max_tokens=settings.num_predict, api_key=settings.groq_api_key,
                    model_kwargs=extra)


def chat(system: str, user: str, temperature: float = 0.0, json_mode: bool = False,
         seed: int | None = None) -> str:
    """Send one system message and one user message. Return the reply as text."""
    chain = CHAT_PROMPT | llm(temperature, json_mode, seed) | StrOutputParser()
    reply = chain.invoke({"system": system, "user": user})
    return reply.strip()


def first_line(reply: str) -> str:
    """The first line of a reply, without quotes."""
    lines = reply.splitlines()
    if not lines:
        return ""
    return lines[0].strip().strip('"')
# endregion


# region Generation
def format_passages(texts: list[str]) -> str:
    """Number the passages: [1] first text, [2] second text, ..."""
    blocks = []
    for number, text in enumerate(texts, start=1):
        blocks.append(f"[{number}] {text}")
    return "\n\n".join(blocks)


def make_feedback(rejected: list[str] | None) -> str:
    """Tell the model which sentences failed the check last time."""
    if not rejected:
        return ""
    bullet_list = "\n".join("- " + sentence for sentence in rejected)
    return (
        "A previous answer was rejected because these statements are NOT supported by the passages:\n"
        + bullet_list
        + f"\nDo not repeat them. State only what the passages say, or reply: {ABSTAIN}\n\n"
    )


def generate_from_texts(question: str, texts: list[str], rejected: list[str] | None = None,
                        temperature: float = 0.0, seed: int | None = None, strict: bool = True,
                        system: str | None = None) -> str:
    """Answer a question from passage texts."""
    if not texts:
        return ABSTAIN

    if not system:
        system = STRICT_SYSTEM if strict else LOOSE_SYSTEM
    chain = ANSWER_PROMPT | llm(temperature, seed=seed) | StrOutputParser()
    answer = chain.invoke({
        "system": system,
        "feedback": make_feedback(rejected),
        "passages": format_passages(texts),
        "question": question,
    })
    return answer.strip()


def is_overview(passages: list) -> bool:
    return bool(passages) and passages[0].found_by == "overview"


def system_for(passages: list) -> str:
    return OVERVIEW_SYSTEM if is_overview(passages) else STRICT_SYSTEM


def generate(question: str, passages: list, rejected: list[str] | None = None) -> str:
    """Answer a question from Passage objects."""
    texts = [p.text for p in passages]
    return generate_from_texts(question, texts, rejected=rejected, system=system_for(passages))


def stream_answer(question: str, passages: list):
    """Like generate(), but gives the answer piece by piece while it is written."""
    if not passages:
        yield ABSTAIN
        return
    texts = [p.text for p in passages]
    chain = ANSWER_PROMPT | llm() | StrOutputParser()
    inputs = {
        "system": system_for(passages),
        "feedback": "",
        "passages": format_passages(texts),
        "question": question,
    }
    for piece in chain.stream(inputs):
        yield piece
# endregion


# region Rewriting questions
# Words that point back at the conversation.
_POINTS_BACK = re.compile(
    r"\b(it|its|he|his|him|she|her|they|their|them|this|that|these|those|one|ones|former|latter|same|"
    r"above|previous|more|else|another|there)\b|^\W*(and|but|also|so|or|what about|how about|why)\b",
    re.IGNORECASE)


def needs_history(question: str) -> bool:
    """True for follow-ups ("who does the first one?"). A full question is left as it
    is, because the small model sometimes drops a word when it rewrites."""
    is_short = len(question.split()) <= 3
    return is_short or _POINTS_BACK.search(question) is not None


def standalone_question(question: str, history: list[tuple[str, str]] | None) -> str:
    """Chat memory: turn "and for sick leave?" into a full question."""
    if not history or not needs_history(question):
        return question

    turns = []
    for old_question, old_answer in history[-settings.memory_turns:]:
        turns.append(f"User: {old_question}\nAssistant: {old_answer}")
    conversation = "\n".join(turns)

    reply = chat(CONDENSE_SYSTEM, f"Conversation:\n{conversation}\n\nFollow-up question: {question}")
    rewritten = first_line(reply)
    looks_fine = rewritten.endswith("?") or len(rewritten) > 8
    return rewritten if looks_fine else question


def rewrite_query(question: str) -> str:
    """Ask the LLM for a better search query. If it fails, keep the question."""
    query = first_line(chat(REWRITE_SYSTEM, question))
    return query or question
# endregion


# region Abstention
_REFUSAL = re.compile(
    r"no (?:information|mention)|(?:does|do|did)(?: not|n't) (?:mention|provide|specify|state|contain|say|include)"
    r"|not (?:mentioned|provided|specified|stated)|cannot be determined|not enough information")
_ABOUT_SOURCE = re.compile(r"passage|context|document|text|information|provided")


def is_abstention(answer: str) -> bool:
    """True for "I don't know" and for refusals in other words, such as
    "There is no information in the passages about ..."."""
    start = answer.lower().replace("’", "'").lstrip(' "')[:200]
    if start.startswith(ABSTAIN.lower()) or start.startswith("i do not know"):
        return True
    is_refusal = _REFUSAL.search(start) is not None
    talks_about_source = _ABOUT_SOURCE.search(start) is not None
    return is_refusal and talks_about_source
# endregion
