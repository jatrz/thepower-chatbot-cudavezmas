"""Pruebas offline del flujo multiagente LangGraph."""

from dataclasses import replace

import pytest

from langchain_core.messages import (
    AIMessage,
    ToolMessage,
)

from equipo_langgraph import (
    RESPUESTA_SEGURA,
    construir_grafo,
    extraer_texto,
)

from multiagent.settings import Settings
from multiagent.tienda import Tienda


class ModeloSimulado:
    """Modelo determinista sin acceso a servicios externos."""

    def __init__(self, respuestas):
        self.respuestas = list(respuestas)
        self.invocaciones = []
        self.herramientas = []

    def bind_tools(self, herramientas):
        self.herramientas = list(herramientas)
        return self

    def invoke(self, mensajes):
        self.invocaciones.append(list(mensajes))

        if not self.respuestas:
            raise AssertionError(
                "No quedan respuestas simuladas."
            )

        respuesta = self.respuestas.pop(0)

        if isinstance(respuesta, Exception):
            raise respuesta

        return respuesta


def texto(contenido):
    return AIMessage(
        content=contenido,
        response_metadata={
            "stop_reason": "end_turn"
        },
    )


def llamada(nombre, argumentos, identificador):
    return {
        "name": nombre,
        "args": argumentos,
        "id": identificador,
        "type": "tool_call",
    }


def herramientas(*llamadas):
    return AIMessage(
        content="",
        tool_calls=list(llamadas),
        response_metadata={
            "stop_reason": "tool_use"
        },
    )


def ejecutar(
    clasificacion,
    respuestas,
    consulta="Consulta de prueba",
    tienda=None,
    config=None,
):
    tienda = tienda if tienda is not None else Tienda()

    config = (
        config if config is not None else Settings()
    )

    clasificador = ModeloSimulado(
        [clasificacion]
    )

    especialista = ModeloSimulado(
        respuestas
    )

    app = construir_grafo(
        config,
        tienda=tienda,
        modelos=(clasificador, especialista),
    )

    resultado = app.invoke(
        {
            "consulta": consulta,
            "mensajes": [],
            "rondas_herramientas": 0,
            "respuesta": "",
            "error": None,
        },
        config={
            "recursion_limit": (
                2 * config.max_tool_rounds + 10
            ),
        },
    )

    return resultado, clasificador, especialista


def test_seguimiento_pedido():
    resultado, clasificador, especialista = ejecutar(
        texto("pedido"),
        [
            herramientas(
                llamada(
                    "consultar_pedido",
                    {"pedido_id": "1234"},
                    "call_1",
                )
            ),
            texto(
                "Enviado por RayoExpress. "
                "Entrega prevista 16/12/2026."
            ),
        ],
        consulta="¿Dónde está mi pedido 1234?",
    )

    assert resultado["categoria"] == "pedido"
    assert resultado["clasificacion_valida"]
    assert resultado["error"] is None
    assert resultado["rondas_herramientas"] == 1

    assert "RayoExpress" in resultado["respuesta"]

    assert len(resultado["herramientas"]) == 1

    assert (
        resultado["herramientas"][0]["nombre"]
        == "consultar_pedido"
    )

    assert len(clasificador.invocaciones) == 1
    assert len(especialista.invocaciones) == 2

    assert clasificador.herramientas == []
    assert len(especialista.herramientas) == 3

    assert any(
        isinstance(mensaje, ToolMessage)
        for mensaje in especialista.invocaciones[-1]
    )


def test_devolucion_con_incidencia():
    resultado, _, _ = ejecutar(
        texto("devolucion"),
        [
            herramientas(
                llamada(
                    "consultar_pedido",
                    {"pedido_id": "1236"},
                    "call_1",
                ),
                llamada(
                    "buscar_faq",
                    {"tema": "devoluciones"},
                    "call_2",
                ),
            ),
            herramientas(
                llamada(
                    "abrir_incidencia",
                    {
                        "pedido_id": "1236",
                        "motivo": "Solicitud de devolución",
                    },
                    "call_3",
                )
            ),
            texto(
                "Incidencia INC-0001 abierta. "
                "Pendiente de revisión humana."
            ),
        ],
        consulta="Quiero devolver mi pedido 1236.",
    )

    assert resultado["categoria"] == "devolucion"
    assert resultado["error"] is None
    assert resultado["rondas_herramientas"] == 2

    assert len(resultado["herramientas"]) == 3
    assert len(resultado["incidencias"]) == 1

    assert (
        resultado["incidencias"][0]["numero"]
        == "INC-0001"
    )


def test_consulta_general():
    resultado, _, _ = ejecutar(
        texto("duda_general"),
        [
            herramientas(
                llamada(
                    "buscar_faq",
                    {"tema": "envio"},
                    "call_1",
                )
            ),
            texto(
                "El envío cuesta 9,95 euros. "
                "Gratis desde 1.000 euros."
            ),
        ],
    )

    assert resultado["categoria"] == "duda_general"
    assert resultado["error"] is None
    assert len(resultado["herramientas"]) == 1
    assert resultado["incidencias"] == []


@pytest.mark.parametrize(
    "categoria",
    [
        "categoria_invalida",
        "",
        "pedido y devolucion",
    ],
)
def test_fallback_clasificacion(categoria):
    resultado, _, especialista = ejecutar(
        texto(categoria),
        [texto("Respuesta de prueba.")],
    )

    assert resultado["categoria"] == "duda_general"
    assert not resultado["clasificacion_valida"]
    assert resultado["fallback_aplicado"]
    assert resultado["error"] is None

    assert len(especialista.invocaciones) == 1


def test_error_clasificador():
    resultado, _, especialista = ejecutar(
        RuntimeError("Fallo simulado"),
        [],
    )

    assert (
        resultado["error"]
        == "clasificador:RuntimeError"
    )

    assert resultado["respuesta"] == RESPUESTA_SEGURA
    assert resultado["fallback_aplicado"]
    assert especialista.invocaciones == []
    assert resultado["herramientas"] == []


def test_error_especialista():
    resultado, _, _ = ejecutar(
        texto("pedido"),
        [RuntimeError("Fallo simulado")],
    )

    assert (
        resultado["error"]
        == "especialista:RuntimeError"
    )

    assert resultado["respuesta"] == RESPUESTA_SEGURA
    assert resultado["herramientas"] == []


def test_herramienta_no_permitida():
    resultado, _, especialista = ejecutar(
        texto("pedido"),
        [
            herramientas(
                llamada(
                    "herramienta_inexistente",
                    {},
                    "call_1",
                )
            ),
            texto("No puedo realizar esa operación."),
        ],
    )

    mensajes = especialista.invocaciones[-1]

    errores = [
        m.content
        for m in mensajes
        if isinstance(m, ToolMessage)
    ]

    assert any(
        "Herramienta no permitida" in e
        for e in errores
    )

    assert resultado["error"] is None
    assert resultado["herramientas"] == []


def test_argumentos_invalidos():
    resultado, _, especialista = ejecutar(
        texto("pedido"),
        [
            herramientas(
                llamada(
                    "consultar_pedido",
                    {},
                    "call_1",
                )
            ),
            texto("Necesito el número de pedido."),
        ],
    )

    errores = [
        m.content
        for m in especialista.invocaciones[-1]
        if isinstance(m, ToolMessage)
    ]

    assert any(
        "ERROR_HERRAMIENTA" in e
        for e in errores
    )

    assert resultado["error"] is None
    assert resultado["incidencias"] == []


def test_fallo_interno_herramienta(monkeypatch):
    tienda = Tienda()

    def fallo(*args, **kwargs):
        raise RuntimeError("Detalle interno")

    monkeypatch.setattr(
        tienda._original,
        "consultar_pedido",
        fallo,
    )

    resultado, _, especialista = ejecutar(
        texto("pedido"),
        [
            herramientas(
                llamada(
                    "consultar_pedido",
                    {"pedido_id": "1234"},
                    "call_1",
                )
            ),
            texto(
                "No he podido consultar el pedido."
            ),
        ],
        tienda=tienda,
    )

    assert resultado["error"] is None

    assert (
        resultado["herramientas"][0]["error"]
        == "RuntimeError"
    )

    assert len(especialista.invocaciones) == 2

    assert "Detalle interno" not in resultado["respuesta"]


def test_limite_herramientas():
    config = replace(
        Settings(),
        max_tool_rounds=2,
    )

    respuestas = [
        herramientas(
            llamada(
                "buscar_faq",
                {"tema": "envio"},
                f"call_{i}",
            )
        )
        for i in range(3)
    ]

    resultado, _, especialista = ejecutar(
        texto("duda_general"),
        respuestas,
        config=config,
    )

    assert resultado["error"] == "limite_herramientas"
    assert resultado["respuesta"] == RESPUESTA_SEGURA

    assert resultado["rondas_herramientas"] == 2
    assert len(resultado["herramientas"]) == 2
    assert len(especialista.invocaciones) == 3


def test_incidencia_duplicada():
    argumentos = {
        "pedido_id": "1236",
        "motivo": "Solicitud de devolución",
    }

    resultado, _, _ = ejecutar(
        texto("devolucion"),
        [
            herramientas(
                llamada(
                    "abrir_incidencia",
                    argumentos,
                    "call_1",
                )
            ),
            herramientas(
                llamada(
                    "abrir_incidencia",
                    argumentos,
                    "call_2",
                )
            ),
            texto("Incidencia INC-0001 registrada."),
        ],
    )

    assert len(resultado["incidencias"]) == 1
    assert len(resultado["herramientas"]) == 2

    assert resultado["herramientas"][1][
        "resultado"
    ].startswith("INCIDENCIA_EXISTENTE")


def test_respuesta_vacia():
    resultado, _, _ = ejecutar(
        texto("duda_general"),
        [texto("")],
    )

    assert resultado["respuesta"] == RESPUESTA_SEGURA


def test_respuesta_sin_herramientas():
    resultado, _, especialista = ejecutar(
        texto("duda_general"),
        [texto("¡Hola! ¿En qué puedo ayudarte?")],
    )

    assert resultado["error"] is None
    assert resultado["rondas_herramientas"] == 0
    assert resultado["herramientas"] == []
    assert len(especialista.invocaciones) == 1


def test_pedido_inexistente_sin_incidencia():
    resultado, _, _ = ejecutar(
        texto("pedido"),
        [
            herramientas(
                llamada(
                    "consultar_pedido",
                    {"pedido_id": "9999"},
                    "call_1",
                )
            ),
            texto("El pedido 9999 no existe."),
        ],
    )

    assert resultado["error"] is None
    assert resultado["incidencias"] == []

    assert "No existe" in resultado[
        "herramientas"
    ][0]["resultado"]


def test_extraccion_texto_por_bloques():
    mensaje = AIMessage(
        content=[
            {
                "type": "text",
                "text": "Primera parte. ",
            },
            {
                "type": "text",
                "text": "Segunda parte.",
            },
        ]
    )

    assert extraer_texto(mensaje) == (
        "Primera parte. Segunda parte."
    )


def test_aislamiento_entre_ejecuciones():
    primera, _, _ = ejecutar(
        texto("devolucion"),
        [
            herramientas(
                llamada(
                    "abrir_incidencia",
                    {
                        "pedido_id": "1236",
                        "motivo": "Devolución",
                    },
                    "call_1",
                )
            ),
            texto("Incidencia abierta."),
        ],
    )

    segunda, _, _ = ejecutar(
        texto("duda_general"),
        [texto("Consulta independiente.")],
    )

    assert len(primera["incidencias"]) == 1
    assert segunda["incidencias"] == []
    assert segunda["herramientas"] == []
