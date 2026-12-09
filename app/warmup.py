"""Load the models in the background, so the web page opens at once.

start()       begin loading (only the first call does something)
status()      a short text for the page, "" when everything is ready
wait()        stop here until loading is finished
"""

import threading
import time

from app.config import settings

# region State
_lock = threading.Lock()
_finished = threading.Event()
_state = {"started": False, "step": "Starting", "errors": [], "seconds": 0.0}
# endregion


# region Steps
def load_search() -> None:
    from app.ingest import get_embedder
    from app.retrieve import get_reranker

    get_embedder()
    get_reranker()


def load_checker() -> None:
    from app.detectors import lettuce, nli

    nli.get_nli()
    if "lettuce" in settings.method_list(deep=True):
        lettuce.get_lettuce()


def load_llama() -> None:
    """Ask Ollama to put Llama in memory. Without this the first answer waits for it."""
    if settings.provider != "ollama":
        return
    from app.generate import llm

    model = llm()
    model.num_predict = 1   # one word is enough to load it
    model.invoke("Hi")


STEPS = [
    ("Loading the search models", load_search),
    ("Loading the checking model", load_checker),
    ("Loading Llama", load_llama),
]
# endregion


# region Public functions
def _load_all() -> None:
    started = time.perf_counter()
    for title, load in STEPS:
        _state["step"] = title
        try:
            load()
        except Exception as exc:  # show the problem on the page, do not crash
            _state["errors"].append(f"{title} failed: {exc}")
    _state["seconds"] = round(time.perf_counter() - started, 1)
    _state["step"] = ""
    _finished.set()


def start() -> None:
    with _lock:
        if _state["started"]:
            return
        _state["started"] = True
        threading.Thread(target=_load_all, daemon=True).start()


def wait() -> None:
    """Never load the same model twice: a question waits for the background work."""
    start()
    _finished.wait()


def ready() -> bool:
    return _finished.is_set()


def status() -> str:
    return _state["step"]


def errors() -> list[str]:
    return list(_state["errors"])
# endregion
