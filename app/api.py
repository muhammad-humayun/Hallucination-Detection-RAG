"""REST API for the assistant.

Run:   uvicorn app.api:app --port 8000        then open http://localhost:8000/docs
"""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app import ask, logs
from app.config import DOCS_DIR, settings
from app.ingest import UnreadableFile, get_collection, ingest_file

app = FastAPI(title="Self-Checking RAG Assistant",
              description="Answers questions from your documents and scores each answer for hallucination.")
ALLOWED = {".pdf", ".txt", ".md"}


# region Models
class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    check: bool = Field(True, description="False = plain RAG without verification")
    deep: bool = Field(False, description="Also run the LLM judge, shown but not counted in the score (slower)")
    history: list[tuple[str, str]] = Field(
        default_factory=list, description="Earlier [question, answer] pairs, for follow-up questions")
# endregion


# region Endpoints
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": settings.llm_name, "chunks": get_collection().count()}


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    name = Path(file.filename or "").name          # drop any folder part of the name
    if Path(name).suffix.lower() not in ALLOWED:
        raise HTTPException(400, f"Only {', '.join(sorted(ALLOWED))} files are accepted.")
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    path = DOCS_DIR / name
    path.write_bytes(await file.read())
    try:
        return {"file": name, "chunks": ingest_file(path, get_collection())}
    except UnreadableFile as problem:
        path.unlink(missing_ok=True)
        raise HTTPException(400, str(problem))


@app.post("/ask")
def ask_question(req: AskRequest) -> dict:
    try:
        result = ask.answer_question(req.question, check=req.check, deep=req.deep, history=req.history)
    except Exception as exc:
        raise HTTPException(503, f"Could not answer: {exc}") from exc
    return ask.result_to_dict(result)


@app.get("/logs")
def history(limit: int = 50) -> list[dict]:
    return logs.read_logs(min(max(limit, 1), 500))
# endregion
