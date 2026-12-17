"""Argumentos offline de los evaluadores definitivos."""

import importlib.util
import json
import socket

from pathlib import Path

import pytest

from multiagent.seguridad import RESPUESTA_SEGURA
from multiagent.settings import Settings


ROOT = Path(__file__).resolve().parents[1]


def cargar(nombre):
    ruta = ROOT / "scripts" / f"{nombre}.py"
    spec = importlib.util.spec_from_file_location(
        f"evaluador_{nombre}",
        ruta,
    )
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


LANGGRAPH = cargar("evaluar_langgraph")
CREWAI = cargar("evaluar_crewai")


@pytest.fixture(autouse=True)
def bloquear_red(monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("Conexion externa bloqueada")

    monkeypatch.setattr(socket.socket, "connect", prohibido)
    monkeypatch.setattr(
        socket.socket,
        "connect_ex",
        prohibido,
    )


def test_argumentos_y_destinos_predeterminados():
    langgraph = LANGGRAPH.analizar_argumentos([])
    crewai = CREWAI.analizar_argumentos([])

    assert langgraph.revisor is False
    assert langgraph.salida is None
    assert langgraph.reanudar is None
    assert crewai.ejecutar is False
    assert crewai.revisor is False
    assert crewai.salida is None

    assert LANGGRAPH.resolver_salida(
        None,
        LANGGRAPH.SALIDA,
    ) == LANGGRAPH.SALIDA
    assert CREWAI.resolver_salida(
        None,
        CREWAI.DESTINO,
    ) == CREWAI.DESTINO

    assert LANGGRAPH.SALIDA == (
        ROOT / "evidencias/s14/langgraph/desarrollo/resultados.json"
    )
    assert CREWAI.DESTINO == (
        ROOT / "evidencias/s14/crewai/desarrollo/resultados.json"
    )
    assert [caso[0] for caso in LANGGRAPH.CASOS] == [
        "C01", "C02", "C03", "C04", "C05", "C06",
    ]
    assert [caso[0] for caso in CREWAI.CASOS] == [
        "C01", "C02", "C03", "C04", "C05", "C06",
    ]
    assert [caso[1] for caso in LANGGRAPH.CASOS] == [
        caso[1] for caso in CREWAI.CASOS
    ]


def test_salida_relativa_respecto_a_la_raiz():
    relativo = "evidencias/s14/langgraph/final/resultados.json"

    assert LANGGRAPH.resolver_salida(
        relativo,
        LANGGRAPH.SALIDA,
    ) == ROOT / relativo

    with pytest.raises(ValueError):
        CREWAI.resolver_salida("   ", CREWAI.DESTINO)


def test_no_sobrescribe_evidencia_existente(tmp_path):
    existente = tmp_path / "resultados.json"
    existente.write_text('{"historico": true}\n', encoding="utf-8")
    antes = existente.read_bytes()

    with pytest.raises(FileExistsError):
        LANGGRAPH.main([
            "--salida",
            str(existente),
            "--revisor",
        ])

    with pytest.raises(FileExistsError):
        CREWAI.main([
            "--ejecutar",
            "--revisor",
            "--salida",
            str(existente),
        ])

    assert existente.read_bytes() == antes


def test_crewai_offline_no_crea_salida(tmp_path, capsys):
    destino = tmp_path / "nuevo.json"

    assert CREWAI.main([
        "--revisor",
        "--salida",
        str(destino),
    ]) == 0

    assert not destino.exists()
    salida = capsys.readouterr().out
    assert "MODO OFFLINE" in salida
    assert str(destino) in salida


def resultado_simulado(consulta, con_revisor, categoria):
    return {
        "framework": "simulado",
        "revisor_habilitado": con_revisor,
        "revisiones": (
            [{"aprobada": True, "valida": True}]
            if con_revisor
            else []
        ),
        "correcciones_realizadas": 0,
        "consulta": consulta,
        "categoria": categoria,
        "clasificacion_valida": True,
        "fallback_aplicado": False,
        "respuesta": "Respuesta simulada.",
        "herramientas": [],
        "incidencias": [],
        "rondas_herramientas": 0,
        "uso_modelos": {
            "claude-test": {
                "input_tokens": 10,
                "output_tokens": 4,
                "total_tokens": 14,
            },
        },
        "latencia_s": 0.2,
        "error": None,
        "error_tipo": None,
        "observabilidad": {
            "solicitado": False,
            "inicializado": False,
            "exportacion_confirmada": False,
            "error": None,
            "trace_id": "traza-offline",
        },
    }


def test_langgraph_registra_revisor_y_traza(
    monkeypatch,
    tmp_path,
):
    destino = tmp_path / "langgraph.json"
    llamadas = []
    esperadas = {
        consulta: categoria
        for _, consulta, categoria in LANGGRAPH.CASOS
    }

    def atender(consulta, config=None, *, con_revisor=False):
        llamadas.append((consulta, con_revisor))
        return resultado_simulado(
            consulta,
            con_revisor,
            esperadas[consulta],
        )

    monkeypatch.setattr(LANGGRAPH, "atender", atender)
    monkeypatch.setattr(
        LANGGRAPH,
        "load_settings",
        lambda: Settings(api_key="offline-test"),
    )

    LANGGRAPH.main([
        "--revisor",
        "--salida",
        str(destino),
    ])

    datos = json.loads(destino.read_text(encoding="utf-8"))

    assert [item[0] for item in llamadas] == [
        caso[1] for caso in LANGGRAPH.CASOS
    ]
    assert all(item[1] is True for item in llamadas)
    assert datos["revisor_activo"] is True
    assert datos["evaluacion_humana"] == "pendiente"
    assert datos["agregado"]["evaluacion_semantica"] == (
        "pendiente"
    )
    assert datos["agregado"]["respuestas_correctas"] is None
    assert datos["observabilidad"][
        "exportacion_confirmada"
    ] is False
    assert datos["completado"] is True
    assert len(datos["resultados"]) == 6

    for consulta in datos["observabilidad"]["consultas"]:
        assert consulta["revisor_habilitado"] is True
        assert consulta["trace_id"] == "traza-offline"
        assert consulta["exportacion_confirmada"] is False
        assert consulta["revisiones"] == 1
        assert consulta["correcciones_realizadas"] == 0

    for resultado in datos["resultados"]:
        assert resultado["correcta"] is None
        assert "tokens_totales" in resultado["metricas"]
        assert "cache_lectura" in resultado["metricas"]
        assert "coste_usd" in resultado["metricas"]
        assert "incidencias" in resultado["metricas"]


def test_crewai_registra_revisor_sin_confirmar_exportacion(
    monkeypatch,
    tmp_path,
):
    destino = tmp_path / "crewai.json"
    llamadas = []
    esperadas = {
        consulta: categoria
        for _, consulta, categoria in CREWAI.CASOS
    }

    def atender(consulta, config=None, *, con_revisor=False):
        llamadas.append((consulta, con_revisor))
        return resultado_simulado(
            consulta,
            con_revisor,
            esperadas[consulta],
        )

    def resumir(resultado, tarifas):
        return {
            "tokens_entrada": 10,
            "tokens_entrada_sin_cache": 8,
            "tokens_salida": 4,
            "tokens_lectura_cache": 2,
            "tokens_escritura_cache": 0,
            "tokens_totales": 14,
            "solicitudes_exitosas": 1,
            "herramientas": 0,
            "incidencias": 0,
            "latencia_s": resultado["latencia_s"],
            "coste_usd": 0.01,
        }

    monkeypatch.setattr(CREWAI, "atender", atender)
    monkeypatch.setattr(CREWAI, "resumir_crewai", resumir)
    monkeypatch.setattr(
        CREWAI,
        "load_settings",
        lambda: Settings(api_key="offline-test"),
    )

    assert CREWAI.main([
        "--ejecutar",
        "--revisor",
        "--salida",
        str(destino),
    ]) == 0

    datos = json.loads(destino.read_text(encoding="utf-8"))

    assert [item[0] for item in llamadas] == [
        caso[1] for caso in CREWAI.CASOS
    ]
    assert all(item[1] is True for item in llamadas)
    assert datos["revisor"] is True
    assert datos["evaluacion_humana"] == "pendiente"
    assert datos["agregado"]["correctitud_semantica"] == (
        "pendiente"
    )
    assert datos["observabilidad"][
        "exportacion_confirmada"
    ] is False
    assert datos["agregado"]["tokens_lectura_cache"] == 12
    assert datos["agregado"]["coste_usd"] == 0.06
    assert datos["completado"] is True

    for consulta in datos["observabilidad"]["consultas"]:
        assert consulta["revisor_habilitado"] is True
        assert consulta["trace_id"] == "traza-offline"
        assert consulta["exportacion_confirmada"] is False


def test_continuacion_ante_error_funcional_controlado(
    monkeypatch,
    tmp_path,
):
    destino_langgraph = tmp_path / "langgraph.json"
    destino_crewai = tmp_path / "crewai.json"
    llamadas = []
    esperadas = {
        consulta: categoria
        for _, consulta, categoria in LANGGRAPH.CASOS
    }

    def atender(consulta, config=None, *, con_revisor=False):
        llamadas.append(consulta)
        resultado = resultado_simulado(
            consulta,
            con_revisor,
            esperadas[consulta],
        )
        if consulta == LANGGRAPH.CASOS[1][1]:
            resultado["error"] = "revision_no_aprobada"
            resultado["respuesta"] = RESPUESTA_SEGURA
        return resultado

    def resumir(resultado, tarifas):
        return {
            "tokens_entrada": 10,
            "tokens_entrada_sin_cache": 8,
            "tokens_salida": 4,
            "tokens_lectura_cache": 2,
            "tokens_escritura_cache": 0,
            "tokens_totales": 14,
            "solicitudes_exitosas": 1,
            "herramientas": 0,
            "incidencias": 0,
            "latencia_s": resultado["latencia_s"],
            "coste_usd": 0.01,
        }

    monkeypatch.setattr(LANGGRAPH, "atender", atender)
    monkeypatch.setattr(CREWAI, "atender", atender)
    monkeypatch.setattr(CREWAI, "resumir_crewai", resumir)
    monkeypatch.setattr(
        LANGGRAPH,
        "load_settings",
        lambda: Settings(api_key="offline-test"),
    )
    monkeypatch.setattr(
        CREWAI,
        "load_settings",
        lambda: Settings(api_key="offline-test"),
    )

    LANGGRAPH.main([
        "--revisor",
        "--salida",
        str(destino_langgraph),
    ])
    assert CREWAI.main([
        "--ejecutar",
        "--revisor",
        "--salida",
        str(destino_crewai),
    ]) == 0

    assert len(llamadas) == 12

    for destino in (destino_langgraph, destino_crewai):
        datos = json.loads(destino.read_text(encoding="utf-8"))
        assert datos["completado"] is True
        assert datos["evaluacion_humana"] == "pendiente"
        assert datos["observabilidad"][
            "exportacion_confirmada"
        ] is False
        assert len(datos["resultados"]) == 6
        fallo = datos["resultados"][1]
        assert fallo["error"] == "revision_no_aprobada"
        assert fallo["respuesta"].startswith(RESPUESTA_SEGURA)
        assert fallo["correcta"] is None
        assert fallo["categoria_correcta"] is True


def test_error_no_controlado_sigue_deteniendo(
    monkeypatch,
    tmp_path,
):
    destino = tmp_path / "langgraph.json"
    crew = tmp_path / "crewai.json"
    llamadas = []

    def atender(consulta, config=None, *, con_revisor=False):
        llamadas.append(consulta)
        resultado = resultado_simulado(
            consulta,
            con_revisor,
            "pedido",
        )
        if len(llamadas) == 1:
            resultado["error"] = {"tipo": "inesperado"}
            resultado["respuesta"] = "sin proteccion"
        return resultado

    monkeypatch.setattr(LANGGRAPH, "atender", atender)
    monkeypatch.setattr(
        LANGGRAPH,
        "load_settings",
        lambda: Settings(api_key="offline-test"),
    )

    with pytest.raises(RuntimeError, match="Error en C01"):
        LANGGRAPH.main([
            "--salida",
            str(destino),
        ])

    datos = json.loads(destino.read_text(encoding="utf-8"))
    assert datos["completado"] is False
    assert datos["resultados"][0]["correcta"] is None
    assert datos["resultados"][0]["error"] == {
        "tipo": "inesperado",
    }

    monkeypatch.setattr(CREWAI, "atender", atender)
    monkeypatch.setattr(
        CREWAI,
        "resumir_crewai",
        lambda resultado, tarifas: {
            "tokens_totales": 0,
            "coste_usd": None,
        },
    )
    monkeypatch.setattr(
        CREWAI,
        "load_settings",
        lambda: Settings(api_key="offline-test"),
    )

    assert CREWAI.main([
        "--ejecutar",
        "--salida",
        str(crew),
    ]) == 1
    assert len(llamadas) == 2


def test_reanudacion_conserva_consultas_pagadas(
    monkeypatch,
    tmp_path,
):
    origen_real = (
        ROOT
        / "evidencias/s14/langgraph/final/resultados.json"
    )
    antes_real = origen_real.read_bytes()
    origen = tmp_path / "parcial.json"
    origen.write_bytes(antes_real)
    destino = tmp_path / "consolidado.json"
    llamadas = []
    esperadas = {
        consulta: categoria
        for _, consulta, categoria in LANGGRAPH.CASOS
    }

    def atender(consulta, config=None, *, con_revisor=False):
        llamadas.append((consulta, con_revisor))
        return resultado_simulado(
            consulta,
            con_revisor,
            esperadas[consulta],
        )

    monkeypatch.setattr(LANGGRAPH, "atender", atender)
    monkeypatch.setattr(
        LANGGRAPH,
        "load_settings",
        lambda: Settings(api_key="offline-test"),
    )

    with pytest.raises(ValueError, match="destino nuevo"):
        LANGGRAPH.main([
            "--reanudar",
            str(origen),
            "--revisor",
        ])

    with pytest.raises(FileExistsError):
        LANGGRAPH.main([
            "--reanudar",
            str(origen),
            "--revisor",
            "--salida",
            str(origen),
        ])

    assert origen.read_bytes() == antes_real
    assert not destino.exists()

    LANGGRAPH.main([
        "--reanudar",
        str(origen),
        "--revisor",
        "--salida",
        str(destino),
    ])

    assert origen.read_bytes() == antes_real
    assert origen_real.read_bytes() == antes_real
    assert [item[0] for item in llamadas] == [
        caso[1] for caso in LANGGRAPH.CASOS[2:]
    ]
    assert all(item[1] is True for item in llamadas)

    original = json.loads(antes_real)
    datos = json.loads(destino.read_text(encoding="utf-8"))

    assert datos["resultados"][:2] == original["resultados"]
    assert datos["completado"] is True
    assert datos["evaluacion_humana"] == "pendiente"
    assert datos["revisor_activo"] is True
    assert datos["reanudado_desde"].endswith(
        "parcial.json"
    )
    assert datos["observabilidad"][
        "exportacion_confirmada"
    ] is False
    assert len(datos["resultados"]) == 6
    assert datos["resultados"][1]["error"] == (
        "revision_no_aprobada"
    )
    assert datos["resultados"][1]["correcta"] is None
    assert datos["agregado"]["respuestas_correctas"] is None
