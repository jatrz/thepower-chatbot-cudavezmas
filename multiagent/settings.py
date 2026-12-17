"""Configuración compartida por LangGraph y CrewAI."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


DEFAULT_ENV_FILE = (
    Path.home()
    / ".config"
    / "thepower-cudavezmas"
    / ".env.s14"
)


@dataclass(frozen=True)
class Settings:
    classifier_model: str = "claude-haiku-5-5"
    specialist_model: str = "claude-opus-5-5"
    reviewer_model: str = "claude-haiku-5-5"

    api_key: str = field(default="", repr=False)

    max_tokens_classifier: int = 64
    max_tokens_specialist: int = 2000
    max_tokens_reviewer: int = 1024

    max_tool_rounds: int = 5
    max_reviews: int = 1

    timeout_seconds: float = 90.0
    max_retries: int = 1

    langfuse_enabled: bool = False


def load_settings(
    env_file: Path | None = None,
    require_api_key: bool = True,
) -> Settings:
    """Carga configuración sin mostrar credenciales."""

    ruta = Path(
        env_file
        or os.environ.get(
            "CUDA_ENV_FILE",
            str(DEFAULT_ENV_FILE),
        )
    ).expanduser()

    if ruta.is_file():
        load_dotenv(ruta, override=False)

    api_key = os.environ.get(
        "ANTHROPIC_API_KEY", ""
    ).strip()

    if require_api_key and not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY no configurada."
        )

    return Settings(
        classifier_model=os.environ.get(
            "ANTHROPIC_CLASSIFIER_MODEL",
            "claude-haiku-5-5",
        ),
        specialist_model=os.environ.get(
            "ANTHROPIC_SPECIALIST_MODEL",
            "claude-opus-5-5",
        ),
        reviewer_model=os.environ.get(
            "ANTHROPIC_REVIEWER_MODEL",
            "claude-haiku-5-5",
        ),
        api_key=api_key,
        langfuse_enabled=os.environ.get(
            "LANGFUSE_ENABLED", "false"
        ).strip().lower() in {"true", "1", "yes"},
    )
