"""Pruebas offline de la orquestacion real de CrewAI."""

import json
import socket

from types import SimpleNamespace

import pytest

from crewai import Process

import equipo_crewai as modulo

from multiagent.settings import Settings


@pytest.fixture(autouse=True)
def bloquear_red(monkeypatch):
    """Impide conexiones externas durante las pruebas."""

    def prohibido(*args, **kwargs):
        raise AssertionError(
            "Conexion de red no permitida"
        )

    monkeypatch.setattr(
        socket.socket,
        "connect",
        prohibido,
    )

    monkeypatch.setattr(
        socket.socket,
        "connect_ex",
        prohibido,
    )


@pytest.fixture
def config():
    return Settings(
        api_key="offline-test-key",
    )


def simular_modelos(
    monkeypatch,
    config,
    categoria="pedido",
    respuesta="Respuesta simulada.",
    fallo=None,
):
    modelos = modulo.crear_modelos(config)

    llamadas = []

    def llamada_simulada(
        self,
        messages,
        *args,
        **kwargs,
    ):
        self._ultimo_stop_reason = "end_turn"

        es_clasificador = (
            self.model == config.classifier_model
        )

        rol = (
            "clasificador"
            if es_clasificador
            else "especialista"
        )

        llamadas.append({
            "rol": rol,
            "mensajes": messages,
            "tools": kwargs.get("tools"),
        })

        if fallo == rol:
            raise RuntimeError(
                "Fallo simulado del proveedor"
            )

        if es_clasificador:
            return categoria

        return respuesta

    monkeypatch.setattr(
        type(modelos[0]),
        "call",
        llamada_simulada,
    )

    monkeypatch.setattr(
        modulo,
        "crear_modelos",
        lambda config: modelos,
    )

    return modelos, llamadas


def test_estructura_equipo(config):
    equipo, control, tienda, modelos = (
        modulo.construir_equipo(config)
    )

    assert equipo.process == Process.sequential

    assert len(equipo.agents) == 2
    assert len(equipo.tasks) == 2

    assert equipo.agents[0].tools == []

    assert len(equipo.agents[1].tools) == 3

    assert equipo.tasks[1].context == [
        equipo.tasks[0]
    ]

    assert not control.ejecutada
    assert tienda.registro == []

    assert modelos[0] is not modelos[1]


@pytest.mark.parametrize(
    "entrada,esperada,valida",
    [
        ("pedido", "pedido", True),
        ("devolucion", "devolucion", True),
        ("duda_general", "duda_general", True),
        (" PEDIDO ", "pedido", True),
        ("categoria_invalida", "duda_general", False),
        ("pedido y devolucion", "duda_general", False),
        ("", "duda_general", False),
    ],
)
def test_guardrail(
    entrada,
    esperada,
    valida,
):
    control = modulo.ControlClasificacion()

    aceptada, categoria = control.validar(
        SimpleNamespace(raw=entrada)
    )

    assert aceptada
    assert categoria == esperada
    assert control.valida == valida

    assert (
        control.fallback_aplicado
        == (not valida)
    )


@pytest.mark.parametrize(
    "categoria",
    [
        "pedido",
        "devolucion",
        "duda_general",
    ],
)
def test_secuencia_real(
    monkeypatch,
    config,
    categoria,
):
    _, llamadas = simular_modelos(
        monkeypatch,
        config,
        categoria=categoria,
        respuesta="Respuesta final simulada.",
    )

    resultado = modulo.atender(
        "Consulta de prueba",
        config=config,
    )

    assert resultado["error"] is None, resultado

    assert resultado["categoria"] == categoria

    assert resultado["clasificacion_valida"]
    assert not resultado["fallback_aplicado"]

    assert resultado["respuesta"] == (
        "Respuesta final simulada."
    )

    assert [
        llamada["rol"]
        for llamada in llamadas
    ] == [
        "clasificador",
        "especialista",
    ]

    assert not llamadas[0]["tools"]

    assert resultado["incidencias"] == []


def test_transferencia_contexto(
    monkeypatch,
    config,
):
    _, llamadas = simular_modelos(
        monkeypatch,
        config,
        categoria="devolucion",
    )

    resultado = modulo.atender(
        "Quiero devolver el pedido 1236.",
        config=config,
    )

    assert resultado["error"] is None, resultado

    mensajes = json.dumps(
        llamadas[1]["mensajes"],
        ensure_ascii=False,
        default=str,
    )

    assert "1236" in mensajes
    assert "devolucion" in mensajes


def test_fallback_en_ejecucion_real(
    monkeypatch,
    config,
):
    invalida = "ETIQUETA_INVALIDA_XYZ"

    _, llamadas = simular_modelos(
        monkeypatch,
        config,
        categoria=invalida,
    )

    resultado = modulo.atender(
        "Consulta ambigua",
        config=config,
    )

    assert resultado["error"] is None, resultado

    assert resultado["categoria"] == "duda_general"

    assert not resultado["clasificacion_valida"]
    assert resultado["fallback_aplicado"]

    assert len(llamadas) == 2

    mensajes = json.dumps(
        llamadas[1]["mensajes"],
        ensure_ascii=False,
        default=str,
    )

    assert "duda_general" in mensajes

    assert invalida not in mensajes


@pytest.mark.parametrize(
    "rol",
    [
        "clasificador",
        "especialista",
    ],
)
def test_fallo_modelo(
    monkeypatch,
    config,
    rol,
):
    _, llamadas = simular_modelos(
        monkeypatch,
        config,
        fallo=rol,
    )

    resultado = modulo.atender(
        "Consulta de prueba",
        config=config,
    )

    assert resultado["error"] is not None

    assert resultado["respuesta"] == (
        modulo.RESPUESTA_SEGURA
    )

    assert resultado["incidencias"] == []

    if rol == "clasificador":
        assert not any(
            llamada["rol"] == "especialista"
            for llamada in llamadas
        )


def test_consulta_vacia(config):
    with pytest.raises(ValueError):
        modulo.atender(
            "   ",
            config=config,
        )


def test_metricas_iniciales(config):
    modelos = modulo.crear_modelos(config)

    for modelo in modelos:
        uso = modulo.obtener_uso_modelo(modelo)

        assert uso["total_tokens"] == 0
        assert uso["prompt_tokens"] == 0
        assert uso["completion_tokens"] == 0
        assert uso["successful_requests"] == 0


def test_instancias_independientes(config):
    primero = modulo.construir_equipo(config)
    segundo = modulo.construir_equipo(config)

    assert primero[0] is not segundo[0]
    assert primero[1] is not segundo[1]
    assert primero[2] is not segundo[2]

    assert primero[3][0] is not segundo[3][0]
    assert primero[3][1] is not segundo[3][1]

    assert primero[2].registro == []
    assert segundo[2].registro == []
