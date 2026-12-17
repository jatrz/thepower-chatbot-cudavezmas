import pytest

from multiagent.settings import (
    Settings,
    load_settings,
)


def test_modelos_predeterminados():
    config = Settings()

    assert config.classifier_model == "claude-haiku-5-5"
    assert config.specialist_model == "claude-opus-5-5"
    assert config.reviewer_model == "claude-haiku-5-5"


def test_clave_no_visible_en_repr():
    config = Settings(api_key="clave-ficticia")

    assert "clave-ficticia" not in repr(config)


def test_configuracion_sin_credenciales(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(
        "ANTHROPIC_API_KEY", raising=False
    )

    config = load_settings(
        env_file=tmp_path / "inexistente",
        require_api_key=False,
    )

    assert config.api_key == ""


def test_credenciales_obligatorias(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(
        "ANTHROPIC_API_KEY", raising=False
    )

    with pytest.raises(RuntimeError):
        load_settings(
            env_file=tmp_path / "inexistente"
        )


def test_carga_archivo_configuracion(
    monkeypatch, tmp_path
):
    variables = [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_CLASSIFIER_MODEL",
        "ANTHROPIC_SPECIALIST_MODEL",
        "ANTHROPIC_REVIEWER_MODEL",
        "LANGFUSE_ENABLED",
    ]

    for variable in variables:
        monkeypatch.delenv(
            variable, raising=False
        )

    ruta = tmp_path / ".env.test"

    ruta.write_text(
        "ANTHROPIC_API_KEY=clave-ficticia\n"
        "LANGFUSE_ENABLED=true\n",
        encoding="utf-8",
    )

    config = load_settings(env_file=ruta)

    assert config.api_key == "clave-ficticia"
    assert config.langfuse_enabled


def test_variables_entorno_prioritarias(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(
        "ANTHROPIC_API_KEY",
        "clave-entorno",
    )

    ruta = tmp_path / ".env.test"

    ruta.write_text(
        "ANTHROPIC_API_KEY=clave-archivo\n",
        encoding="utf-8",
    )

    config = load_settings(env_file=ruta)

    assert config.api_key == "clave-entorno"
