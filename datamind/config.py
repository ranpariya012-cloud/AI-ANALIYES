"""Application configuration using Pydantic Settings."""

from pathlib import Path
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global configuration for DATAMIND AI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="DATAMIND_",
        extra="ignore",
    )

    mode: Literal["local", "hybrid"] = "local"
    random_seed: int = Field(default=42, ge=0)
    max_upload_mb: int = Field(default=200, ge=1, le=2000)
    workspace_dir: Path = Field(default=Path("./workspaces"))

    # Optional LLM configuration (local-first default: none)
    llm_provider: Literal["none", "ollama", "openai_compatible"] = "none"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "llama3.2"
    llm_api_key: str = ""

    db_timeout_seconds: int = Field(default=15, ge=1, le=120)

    # Large dataset thresholds
    polars_row_threshold: int = 100_000
    preview_row_limit: int = 1_000
    max_plot_points: int = 15_000


settings = Settings()
