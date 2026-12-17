"""Pruebas deterministas adicionales para finalizaciones y herramientas."""

import socket

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
)

from equipo_langgraph import (
    construir_grafo,
    diagnosticar_finalizacion,
)

from multiagent.settings import Settings
from multiagent.tienda import Tienda


@pytest.fixture(autouse=True)
def bloquear_red(monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("Acceso real a red bloqueado")

    monkeypatch.setattr(socket.socket, "connect", prohibido)
    monkeypatch.setattr(socket.socket, "connect_ex", prohibido)


@pytest.mark.parametrize(
    "salida,modo,motivo",
    [
        (
            HumanMessage(content="Texto humano"),
            "texto",
            "tipo_respuesta_invalido",
        ),
        (
            AIMessage(
                content="Texto",
                response_metadata={},
            ),
            "texto",
            "stop_reason_ausente",
        ),
        (
            AIMessage(
                content="Texto",
                response_metadata={
                    "stop_reason": "stop_sequence",
                },
            ),
            "texto",
            "finalizacion_no_valida",
        ),
        (
            AIMessage(
                content="",
                response_metadata={
                    "stop_reason": "tool_use",
                },
            ),
            "herramientas",
            "tool_use_sin_llamadas",
        ),
        (
            AIMessage(
                content="Texto",
                tool_calls=[{
                    "name": "consultar_pedido",
                    "args": {"pedido_id": "1234"},
                    "id": "call_1",
                    "type": "tool_call",
                }],
                response_metadata={
                    "stop_reason": "end_turn",
                },
            ),
            "texto",
            "end_turn_con_llamadas",
        ),
    ],
)
def test_diagnostico_finalizacion_langgraph(
    salida,
    modo,
    motivo,
):
    assert diagnosticar_finalizacion(
        salida,
        modo=modo,
    ) == motivo


class Modelo:
    def __init__(self, respuestas):
        self.respuestas = list(respuestas)

    def bind_tools(self, herramientas, **kwargs):
        return self

    def invoke(self, mensajes):
        return self.respuestas.pop(0)


def mensaje_texto(texto, stop_reason="end_turn"):
    return AIMessage(
        content=texto,
        response_metadata={
            "stop_reason": stop_reason,
        },
    )


def llamada(nombre, argumentos, identificador):
    return {
        "name": nombre,
        "args": argumentos,
        "id": identificador,
        "type": "tool_call",
    }


def ejecutar_lote(llamadas):
    tienda = Tienda()
    clasificador = Modelo([
        mensaje_texto("pedido"),
    ])
    especialista = Modelo([
        AIMessage(
            content="",
            tool_calls=llamadas,
            response_metadata={
                "stop_reason": "tool_use",
            },
        ),
        mensaje_texto("No puedo completar la solicitud."),
    ])

    app = construir_grafo(
        Settings(),
        tienda=tienda,
        modelos=(clasificador, especialista),
    )

    estado = app.invoke(
        {
            "consulta": "Consulta offline",
            "mensajes": [],
            "rondas_herramientas": 0,
            "respuesta": "",
            "error": None,
        },
        config={"recursion_limit": 20},
    )

    return estado, tienda


@pytest.mark.parametrize(
    "llamadas",
    [
        [
            llamada(
                "consultar_pedido",
                {"pedido_id": "1234"},
                "repetido",
            ),
            llamada(
                "buscar_faq",
                {"tema": "envios"},
                "repetido",
            ),
        ],
        [
            llamada(
                "consultar_pedido",
                {"pedido_id": "1234"},
                None,
            ),
        ],
        [
            llamada(
                "consultar_pedido",
                {"pedido_id": "1234"},
                "call_1",
            ),
            llamada(
                "herramienta_inexistente",
                {},
                "call_2",
            ),
        ],
    ],
)
def test_lote_invalido_sin_operaciones(llamadas):
    estado, tienda = ejecutar_lote(llamadas)

    assert tienda.registro == []
    assert tienda.incidencias == []
    assert estado["error"] is None
