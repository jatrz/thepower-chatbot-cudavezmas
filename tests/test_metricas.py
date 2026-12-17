"""Pruebas offline de normalizacion y costes."""

import json

from pathlib import Path

import pytest

from multiagent.metricas import (
    normalizar_crewai,
    calcular_coste,
    resumir_crewai,
)


ROOT = Path(__file__).resolve().parents[1]


def uso_opus():
    return {
        "total_tokens": 3115,
        "prompt_tokens": 2906,
        "completion_tokens": 209,
        "cached_prompt_tokens": 1387,
        "cache_creation_tokens": 1387,
        "reasoning_tokens": 0,
        "successful_requests": 2,
    }


@pytest.fixture
def tarifas():
    ruta = ROOT / (
        "evidencias/s14/tarifas_anthropic_v2.json"
    )

    return json.loads(
        ruta.read_text(encoding="utf-8")
    )


def test_desglose_cache():
    metricas = normalizar_crewai(uso_opus())

    assert metricas["tokens_entrada"] == 2906
    assert metricas["tokens_entrada_sin_cache"] == 132
    assert metricas["tokens_lectura_cache"] == 1387
    assert metricas["tokens_escritura_cache"] == 1387
    assert metricas["tokens_totales"] == 3115


def test_sin_cache():
    uso = uso_opus()

    uso["cached_prompt_tokens"] = 0
    uso["cache_creation_tokens"] = 0

    metricas = normalizar_crewai(uso)

    assert metricas["tokens_entrada_sin_cache"] == 2906
    assert metricas["tokens_totales"] == 3115


def test_coste_opus(tarifas):
    metricas = normalizar_crewai(uso_opus())

    coste = calcular_coste(
        metricas,
        tarifas["modelos"]["claude-opus-5-5"],
    )

    assert coste == pytest.approx(0.0119204)


def test_cache_inconsistente():
    uso = uso_opus()

    uso["cached_prompt_tokens"] = 5000

    with pytest.raises(ValueError):
        normalizar_crewai(uso)


def test_total_inconsistente():
    uso = uso_opus()

    uso["total_tokens"] = 100

    with pytest.raises(ValueError):
        normalizar_crewai(uso)


@pytest.mark.parametrize(
    "valor",
    [-1, None, "100", 1.5, True],
)
def test_metrica_invalida(valor):
    uso = uso_opus()

    uso["prompt_tokens"] = valor

    with pytest.raises(ValueError):
        normalizar_crewai(uso)


def test_campo_ausente():
    uso = uso_opus()

    del uso["completion_tokens"]

    with pytest.raises(ValueError):
        normalizar_crewai(uso)


def test_limite_tarifa_haiku(tarifas):
    metricas = normalizar_crewai(uso_opus())

    metricas["tokens_entrada"] = 100001

    assert calcular_coste(
        metricas,
        tarifas["modelos"]["claude-haiku-5-5"],
    ) is None


def cargar_primera_ejecucion():
    ruta = ROOT / (
        "evidencias/s14/crewai/desarrollo/"
        "primera_ejecucion.json"
    )

    return json.loads(
        ruta.read_text(encoding="utf-8")
    )


def test_evidencia_real_c01(tarifas):
    resultado = cargar_primera_ejecucion()

    resumen = resumir_crewai(resultado, tarifas)

    assert resumen["tokens_totales"] == 3546
    assert resumen["tokens_entrada"] == 3332
    assert resumen["tokens_entrada_sin_cache"] == 558
    assert resumen["tokens_salida"] == 214
    assert resumen["solicitudes_exitosas"] == 3

    assert resumen["coste_usd"] == pytest.approx(
        0.0119655
    )


def test_modelo_desconocido(tarifas):
    resultado = cargar_primera_ejecucion()

    resultado["uso_modelos"]["desconocido"] = (
        uso_opus()
    )

    resumen = resumir_crewai(resultado, tarifas)

    assert resumen["coste_usd"] is None


def test_error_metricas(tarifas):
    resultado = cargar_primera_ejecucion()

    resultado["metricas_error"] = "ErrorSimulado"

    with pytest.raises(ValueError):
        resumir_crewai(resultado, tarifas)


def test_sin_metricas(tarifas):
    resultado = cargar_primera_ejecucion()

    resultado["uso_modelos"] = {}

    with pytest.raises(ValueError):
        resumir_crewai(resultado, tarifas)
