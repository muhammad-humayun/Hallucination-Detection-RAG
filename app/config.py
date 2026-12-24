"""All settings in one place. Override any of them with an environment
variable prefixed RAG_ (for example RAG_LLM_MODEL=qwen2.5:7b) or a .env file."""

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# region Paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = DATA_DIR / "chroma"
DOCS_DIR = DATA_DIR / "docs"
MODELS_DIR = ROOT / "models"
WEIGHTS_FILE = DATA_DIR / "weights.json"   # written by eval/report.py
LOG_DB = DATA_DIR / "logs.db"

# Keep downloaded Hugging Face models inside the project, not on C:.
os.environ.setdefault("HF_HOME", str(MODELS_DIR))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# endregion


# region Settings
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=ROOT / ".env", extra="ignore")

    # LLM provider. With a Groq key, Llama runs on Groq's servers (about 1-2
    # seconds per answer). Without one, it runs locally through Ollama.
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    keep_alive: str = "2h"          # how long Ollama keeps the model in memory

    # Models
    llm_model: str = "llama3.2:3b"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    lettuce_model: str = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
    num_predict: int = 200          # longest answer the LLM may write, in tokens

    # Ingest
    collection: str = "documents"
    chunk_chars: int = 900          # about 150 words per chunk
    chunk_overlap: int = 150

    # Retrieve
    top_k: int = 3                  # passages given to the LLM (fewer = faster on a CPU)
    candidates: int = 20            # passages fetched by each search before re-ranking
    use_hybrid: bool = True         # vector search + BM25 keyword search
    use_rerank: bool = True         # cross-encoder picks the best top_k

    # Agent
    auto_correct: bool = False      # extra (not in the proposal): retry Risky answers, then abstain
    max_retries: int = 2            # hard limit, then the assistant abstains

    # Detection methods. "fast" ones run on every answer; "deep" ones call the
    # LLM again, so they are slower and optional in the app.
    # Default follows our paper: LettuceDetect was the strongest detector on
    # 875 RAGTruth QA answers, and NLI breaks its ties (0.9/0.1 in score.py).
    # Retrieval confidence was near chance (AUROC 0.528), so it is off.
    methods: str = "nli,lettuce"
    deep_methods: str = "consistency,judge"
    # Run in a full check and shown, but not counted in the score: the judge
    # was close to guessing in the paper (AUROC 0.565).
    info_methods: str = "judge"
    # Safety net: LettuceDetect gives 0 to some clear errors ("30 days" for 24).
    # If NLI is this sure a sentence is unsupported, the label is at least Check.
    nli_alarm: float = 0.99
    aggregate: str = "max"          # how sentence risks become one answer risk: max | mean | blend
    nli_window: int = 3             # passage sentences per NLI premise
    nli_top_windows: int = 6        # NLI only reads the windows most similar to the sentence
    memory_turns: int = 3           # earlier question/answer pairs used to understand a follow-up
    contradiction_threshold: float = 0.9
    contradiction_windows: int = 3  # only the N most similar windows may contradict a sentence
    lettuce_threshold: float = 0.5  # minimum confidence for a LettuceDetect span to count
    consistency_samples: int = 3    # extra answers generated for the self-consistency check
    consistency_temperature: float = 1.0

    @property
    def provider(self) -> str:
        return "groq" if self.groq_api_key else "ollama"

    @property
    def llm_name(self) -> str:
        return f"Groq {self.groq_model} (cloud)" if self.groq_api_key else f"Ollama {self.llm_model} (local)"

    def method_list(self, deep: bool = False) -> list[str]:
        names = self.methods + ("," + self.deep_methods if deep else "")
        return [m.strip() for m in names.split(",") if m.strip()]


settings = Settings()
# endregion
