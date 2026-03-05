from pathlib import Path
import os
from pydantic import BaseModel
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


class Settings(BaseModel):
    project_root: Path = PROJECT_ROOT
    source_pdf: Path = Path(__file__).resolve().parents[1] / "State-of-the-Cyber-Security-Sector-in-Ireland-2022-Report.pdf"
    processed_dir: Path = Path(__file__).resolve().parents[1] / "data" / "processed"
    traces_dir: Path = Path(__file__).resolve().parents[1] / "traces"
    parser_backend: str = os.getenv("PARSER_BACKEND", "pdfplumber").lower()
    top_k: int = 8
    enable_llm_agent: bool = os.getenv("ENABLE_LLM_AGENT", "1") == "1"
    llm_strict_mode: bool = os.getenv("LLM_STRICT_MODE", "1") == "1"
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").lower()
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.0-flash")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_base_url: str = os.getenv(
        "GEMINI_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
    )

    @property
    def has_llm_credentials(self) -> bool:
        if self.llm_provider == "gemini":
            return bool(self.gemini_api_key)
        if self.llm_provider == "openai":
            return bool(self.openai_api_key)
        return False


settings = Settings()
