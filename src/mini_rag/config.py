from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _parse_bool(raw: str, default: bool = False) -> bool:
    if not raw:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout_seconds: float = 30.0
    use_mock_llm: bool = True

    db_path: Path = Path("data/rag_index.sqlite3")
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 4
    min_score: float = 0.12

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(override=False)
        api_key = os.getenv("LLM_API_KEY", "").strip()
        default_mock = not bool(api_key)
        return cls(
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").strip(),
            llm_api_key=api_key,
            llm_model=os.getenv("LLM_MODEL", "deepseek-chat").strip(),
            llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
            use_mock_llm=_parse_bool(os.getenv("USE_MOCK_LLM", ""), default=default_mock),
            db_path=Path(os.getenv("DB_PATH", "data/rag_index.sqlite3")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "80")),
            top_k=int(os.getenv("TOP_K", "4")),
            min_score=float(os.getenv("MIN_SCORE", "0.12")),
        )
