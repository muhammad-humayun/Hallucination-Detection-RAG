"""The hallucination detection methods, behind one common interface."""

import time
from concurrent.futures import ThreadPoolExecutor

from app.detectors import consistency, judge, lettuce, nli, retrieval
from app.detectors.common import CheckInput, MethodResult

# region Registry
METHODS = {
    "nli": nli.run,                  # proposal method 1
    "consistency": consistency.run,  # proposal method 2
    "judge": judge.run,              # proposal method 3
    "retrieval": retrieval.run,      # proposal method 4 (optional)
    "lettuce": lettuce.run,          # extra trained detector
}

TITLES = {
    "nli": "NLI claim check",
    "consistency": "Self-consistency",
    "judge": "LLM judge",
    "retrieval": "Retrieval confidence",
    "lettuce": "LettuceDetect",
}


def run_one(name: str, inp: CheckInput) -> MethodResult | None:
    """Run one method and time it. A method that fails gives None."""
    started = time.perf_counter()
    try:
        result = METHODS[name](inp)
    except Exception as exc:
        print(f"[detectors] {name} failed: {exc}")
        return None
    if result is not None:
        result.seconds = round(time.perf_counter() - started, 2)
    return result


# region Run LLM methods at the same time as the others
# The judge and self-consistency mostly wait for Ollama (a separate program), so
# NLI can work in the meantime instead of waiting for them to finish.
LLM_METHODS = {"judge", "consistency"}


def run_methods(inp: CheckInput, names: list[str]) -> dict[str, MethodResult]:
    """Run the named methods. A method that fails is skipped."""
    llm_names = [n for n in names if n in LLM_METHODS]
    other_names = [n for n in names if n not in LLM_METHODS]
    found = {}
    if llm_names and other_names:
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(lambda: {n: run_one(n, inp) for n in llm_names})
            for name in other_names:
                found[name] = run_one(name, inp)
            found.update(waiting.result())
    else:
        for name in names:
            found[name] = run_one(name, inp)

    results = {}
    for name in names:   # keep the order the methods were asked for
        if found.get(name) is not None:
            results[name] = found[name]
    return results
# endregion
# endregion

__all__ = ["CheckInput", "MethodResult", "METHODS", "TITLES", "run_methods"]
