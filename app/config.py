"""All settings live here. Every value can be overridden with an environment variable or .env."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_dotenv()


def env(name: str, default, cast=str):
    return field(default_factory=lambda: cast(os.getenv(name, default)))


@dataclass
class Settings:
    urls_file: str = env("URLS_FILE", str(ROOT / "urls.txt"))
    data_dir: str = env("DATA_DIR", str(ROOT / "data"))

    user_agent: str = env("USER_AGENT", "docs-qa-bot/1.0 (educational project)")
    request_delay: float = env("REQUEST_DELAY", 1.0, float)

    embed_model: str = env("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    chunk_chars: int = env("CHUNK_CHARS", 1400, int)

    top_k: int = env("TOP_K", 5, int)
    min_score: float = env("MIN_SCORE", 0.55, float)
    retrieval_mode: str = env("RETRIEVAL_MODE", "hybrid")  # hybrid | dense

    llm_base_url: str = env("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm_model: str = env("LLM_MODEL", "openai/gpt-oss-120b")
    llm_api_key: str = env("LLM_API_KEY", "")
    llm_timeout: float = env("LLM_TIMEOUT", 60, float)
