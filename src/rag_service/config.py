from dataclasses import dataclass
import os
from pathlib import Path

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_ABSTENTION_THRESHOLD = 0.22
DEFAULT_CHUNK_SIZE = 80
DEFAULT_CHUNK_OVERLAP = 20
DEFAULT_RRF_K = 60
DEFAULT_TOP_K = 3


def resolve_project_root() -> Path:
    """Resolve the repository root whether running from source or installed package."""
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "data").is_dir():
        return candidate
    return Path.cwd()


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    """Runtime configuration loaded from environment variables."""

    gemini_api_key: str | None
    gemini_model: str
    docs_path: Path
    eval_set_path: Path
    abstention_threshold: float
    chunk_size: int
    chunk_overlap: int
    rrf_k: int
    default_top_k: int

    @classmethod
    def from_env(cls) -> "Settings":
        root = resolve_project_root()
        api_key = os.getenv("GEMINI_API_KEY", "").strip() or None
        model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        docs_raw = os.getenv("RAG_DOCS_PATH", "").strip()
        eval_raw = os.getenv("RAG_EVAL_SET_PATH", "").strip()

        return cls(
            gemini_api_key=api_key,
            gemini_model=model,
            docs_path=Path(docs_raw) if docs_raw else root / "data" / "sample_docs.json",
            eval_set_path=Path(eval_raw) if eval_raw else root / "data" / "eval_set.json",
            abstention_threshold=_parse_float_env(
                "RAG_ABSTENTION_THRESHOLD", DEFAULT_ABSTENTION_THRESHOLD
            ),
            chunk_size=_parse_int_env("RAG_CHUNK_SIZE", DEFAULT_CHUNK_SIZE),
            chunk_overlap=_parse_int_env("RAG_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP),
            rrf_k=_parse_int_env("RAG_RRF_K", DEFAULT_RRF_K),
            default_top_k=_parse_int_env("RAG_TOP_K", DEFAULT_TOP_K),
        )
