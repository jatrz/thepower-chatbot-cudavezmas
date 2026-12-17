"""Pruebas offline del diagnostico del revisor CrewAI."""

import json
import socket

from pathlib import Path

import pytest

from equipo_crewai import diagnosticar_revision_crewai
from multiagent.revision import validar_revision


ROOT = Path(__file__).resolve().parents[1]

EVIDENCIAS = (
    ROOT / "evidencias" / "s14" / "crewai" / "avanzado"
)


@pytest.fixture(autouse=True)
def bloquear_red(monkeypatch):
    def bloquear(*args, **kwargs):
        raise AssertionError("Acceso a red bloqueado")

    monkeypatch.setattr(socket.socket, "connect", bloquear)
    monkeypatch.setattr(socket.socket, "connect_ex", bloquear)


@pytest.mark.parametrize(
    "salida,stop_reason,motivo",
    [
        (
            '{"aprobada": true, "comentarios": ""}',
            "end_turn",
            None,
        ),
        (
            '{"aprobada": false, "comentarios": "Corregir."}',
            "end_turn",
            None,
        ),
        (
            '{"aprobada": true, "comentarios": "Correcto."}',
            "end_turn",
            "aprobacion_con_comentarios",
        ),
        (
            '{"aprobada": false, "comentarios": ""}',
            "end_turn",
            "rechazo_sin_comentarios",
        ),
        (
            '{"aprobada": false, "comentarios": "   "}',
            "end_turn",
            "rechazo_sin_comentarios",
        ),
        (
            '{"aprobada": true, "comentarios": ""}',
            "max_tokens",
            "finalizacion_no_valida",
        ),
        (
            '{"aprobada": true, "comentarios": ""}',
            "stop_sequence",
            "finalizacion_no_valida",
        ),
        (
            '{"aprobada": true, "comentarios": ""}',
            None,
            "finalizacion_no_valida",
        ),
        (
            '{"aprobada": true',
            "end_turn",
            "json_invalido",
        ),
        (
            '{"aprobada": "true", "comentarios": ""}',
            "end_turn",
            "booleano_invalido",
        ),
        (
            '{"aprobada": true}',
            "end_turn",
            "claves_invalidas",
        ),
        (
            '{"aprobada": true, "comentarios": 42}',
            "end_turn",
            "tipo_comentarios_invalido",
        ),
        (
            json.dumps({
                "aprobada": False,
                "comentarios": "x" * 1001,
            }),
            "end_turn",
            "comentarios_demasiado_largos",
        ),
        (
            json.dumps({
                "aprobada": False,
                "comentarios": "x" * 1000,
            }),
            "end_turn",
            None,
        ),
        (
            "",
            "end_turn",
            "texto_vacio",
        ),
        (
            None,
            "end_turn",
            "tipo_respuesta_invalido",
        ),
        (
            "[]",
            "end_turn",
            "objeto_json_invalido",
        ),
        (
            '{"aprobada": true, "aprobada": false,'
            '"comentarios": ""}',
            "end_turn",
            "json_invalido",
        ),
    ],
)
def test_diagnostico(salida, stop_reason, motivo):
    assert diagnosticar_revision_crewai(
        salida,
        stop_reason,
    ) == motivo

    if stop_reason == "end_turn":
        assert validar_revision(salida).valida == (
            motivo is None
        )


@pytest.mark.parametrize(
    "identificador,motivo",
    [
        ("R01", "aprobacion_con_comentarios"),
        ("R02", None),
    ],
)
def test_reproduccion_diagnostico_original(
    identificador,
    motivo,
):
    ruta = EVIDENCIAS / "diagnostico_revisor_aislado.json"

    datos = json.loads(ruta.read_text(encoding="utf-8"))

    caso = next(
        r for r in datos["resultados"]
        if r["caso"] == identificador
    )

    assert diagnosticar_revision_crewai(
        caso["salida_ejecutor"],
        caso["stop_reason"],
    ) == motivo


@pytest.mark.parametrize(
    "identificador,aprobada",
    [
        ("R01", True),
        ("R02", False),
    ],
)
def test_reproduccion_revisor_corregido(
    identificador,
    aprobada,
):
    ruta = EVIDENCIAS / "validacion_revisor_corregido.json"

    datos = json.loads(ruta.read_text(encoding="utf-8"))

    caso = next(
        r for r in datos["resultados"]
        if r["caso"] == identificador
    )

    salida = caso["salida_ejecutor"]

    assert diagnosticar_revision_crewai(
        salida,
        caso["stop_reason"],
    ) is None

    revision = validar_revision(salida)

    assert revision.valida
    assert revision.aprobada is aprobada
    assert caso["capturas"][0]["texto"] == salida


def test_evidencia_segunda_ejecucion():
    ruta = EVIDENCIAS / "segunda_ejecucion.json"

    resultado = json.loads(
        ruta.read_text(encoding="utf-8")
    )

    assert resultado["error"] is None
    assert resultado["metricas_error"] is None
    assert resultado["categoria"] == "devolucion"
    assert resultado["revisor_habilitado"] is True

    assert len(resultado["incidencias"]) == 1

    incidencia = resultado["incidencias"][0]

    assert incidencia["numero"] == "INC-0001"
    assert incidencia["pedido_id"] == "1236"

    assert resultado["correcciones_realizadas"] == 0
    assert len(resultado["revisiones"]) == 1

    revision = resultado["revisiones"][0]

    assert revision["valida"] is True
    assert revision["aprobada"] is True
    assert revision["comentarios"] == ""
    assert revision["accion"] == "entregar"

    diagnostico = revision["diagnostico"]

    assert diagnostico["stop_reason"] == "end_turn"
    assert diagnostico["motivo_invalidez"] is None

    agentes = resultado["uso_agentes"]
    modelos = resultado["uso_modelos"]

    assert sum(
        u["total_tokens"] for u in agentes.values()
    ) == sum(
        u["total_tokens"] for u in modelos.values()
    ) == 8041
