"""Integracion offline del tercer agente de LangGraph."""

import json
import socket

from dataclasses import replace

import pytest

from langchain_core.messages import AIMessage

from equipo_langgraph import (
    RESPUESTA_SEGURA,
    construir_grafo,
)
from multiagent.settings import Settings
from multiagent.tienda import Tienda


APROBACION = (
    '{"aprobada": true, "comentarios": ""}'
)

RECHAZO = (
    '{"aprobada": false, '
    '"comentarios": "Corrige la respuesta."}'
)

PROPUESTA = "Respuesta inicial."
CORREGIDA = "Respuesta corregida."


@pytest.fixture(autouse=True)
def bloquear_red(monkeypatch):
    def prohibido(*args, **kwargs):
        pytest.fail(
            "Una prueba offline intento acceder a la red."
        )

    monkeypatch.setattr(
        socket.socket, "connect", prohibido
    )

    monkeypatch.setattr(
        socket.socket, "connect_ex", prohibido
    )


class ModeloSimulado:
    def __init__(self, respuestas):
        self.respuestas = list(respuestas)
        self.invocaciones = []
        self.herramientas = []

    def bind_tools(self, herramientas, **kwargs):
        self.herramientas = list(herramientas)

        return ModeloConHerramientas(self)

    def invoke(self, mensajes, **kwargs):
        return self._invoke(
            mensajes,
            con_herramientas=False,
        )

    def _invoke(self, mensajes, con_herramientas):
        self.invocaciones.append({
            "mensajes": list(mensajes),
            "con_herramientas": con_herramientas,
        })

        if not self.respuestas:
            pytest.fail(
                "Invocacion inesperada del modelo."
            )

        salida = self.respuestas.pop(0)

        if isinstance(salida, Exception):
            raise salida

        if isinstance(salida, str):
            return AIMessage(
                content=salida,
                response_metadata={
                    "stop_reason": "end_turn"
                },
            )

        return salida


class ModeloConHerramientas:
    def __init__(self, modelo):
        self.modelo = modelo

    def invoke(self, mensajes, **kwargs):
        return self.modelo._invoke(
            mensajes,
            con_herramientas=True,
        )


def llamada(nombre, argumentos, identificador):
    return AIMessage(
        content="",
        tool_calls=[{
            "name": nombre,
            "args": argumentos,
            "id": identificador,
            "type": "tool_call",
        }],
        response_metadata={
            "stop_reason": "tool_use"
        },
    )


def ejecutar(
    especialista,
    revisor,
    *,
    clasificador=None,
    consulta="Consulta de prueba",
    max_reviews=1,
    con_revisor=True,
):
    config = replace(
        Settings(api_key="offline-test-key"),
        max_reviews=max_reviews,
    )

    tienda = Tienda()

    modelos = {
        "clasificador": ModeloSimulado(
            clasificador
            if clasificador is not None
            else ["duda_general"]
        ),
        "especialista": ModeloSimulado(
            especialista
        ),
        "revisor": ModeloSimulado(revisor),
    }

    app = construir_grafo(
        config,
        tienda=tienda,
        modelos=(
            modelos["clasificador"],
            modelos["especialista"],
        ),
        con_revisor=con_revisor,
        modelo_revisor=modelos["revisor"],
    )

    estado = app.invoke(
        {
            "consulta": consulta,
            "mensajes": [],
            "rondas_herramientas": 0,
            "respuesta": "",
            "error": None,
        },
        config={"recursion_limit": 30},
    )

    for modelo in modelos.values():
        assert not modelo.respuestas, (
            "Quedaron respuestas simuladas sin consumir."
        )

    return estado, modelos, tienda


def test_aprobacion_inicial():
    estado, modelos, _ = ejecutar(
        [PROPUESTA],
        [APROBACION],
    )

    assert estado["respuesta"] == PROPUESTA
    assert estado["error"] is None
    assert estado["correcciones_realizadas"] == 0
    assert len(estado["revisiones"]) == 1
    assert estado["revisiones"][0]["aprobada"]
    assert not modelos["revisor"].herramientas

    assert not modelos["revisor"].invocaciones[0][
        "con_herramientas"
    ]


def test_rechazo_y_aprobacion():
    estado, modelos, _ = ejecutar(
        [PROPUESTA, CORREGIDA],
        [RECHAZO, APROBACION],
    )

    assert estado["respuesta"] == CORREGIDA
    assert estado["error"] is None
    assert estado["correcciones_realizadas"] == 1

    assert [
        r["accion"] for r in estado["revisiones"]
    ] == ["corregir", "entregar"]

    invocaciones = modelos[
        "especialista"
    ].invocaciones

    assert len(invocaciones) == 2

    assert invocaciones[0][
        "con_herramientas"
    ] is True

    assert invocaciones[1][
        "con_herramientas"
    ] is False


def test_dos_rechazos():
    estado, _, _ = ejecutar(
        [PROPUESTA, CORREGIDA],
        [RECHAZO, RECHAZO],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "revision_no_aprobada"
    assert estado["correcciones_realizadas"] == 1
    assert len(estado["revisiones"]) == 2


def test_revision_invalida():
    estado, _, _ = ejecutar(
        [PROPUESTA],
        ["Texto sin JSON"],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "revision_invalida"
    assert estado["correcciones_realizadas"] == 0
    assert not estado["revisiones"][0]["valida"]


def test_excepcion_revisor():
    estado, _, _ = ejecutar(
        [PROPUESTA],
        [RuntimeError("Fallo simulado")],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "revisor:RuntimeError"


def test_excepcion_correccion():
    estado, _, _ = ejecutar(
        [PROPUESTA, RuntimeError("Fallo simulado")],
        [RECHAZO],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "correccion:RuntimeError"
    assert estado["correcciones_realizadas"] == 1


def test_correccion_vacia():
    estado, _, _ = ejecutar(
        [PROPUESTA, "   "],
        [RECHAZO],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "correccion:ValueError"


def test_correccion_intenta_herramienta():
    estado, _, tienda = ejecutar(
        [
            PROPUESTA,
            llamada(
                "abrir_incidencia",
                {
                    "pedido_id": "1236",
                    "motivo": "Devolucion",
                },
                "call_bloqueada",
            ),
        ],
        [RECHAZO],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "correccion:ValueError"
    assert tienda.registro == []
    assert tienda.incidencias == []


def test_revisor_intenta_herramienta():
    estado, _, tienda = ejecutar(
        [PROPUESTA],
        [
            llamada(
                "consultar_pedido",
                {"pedido_id": "1234"},
                "call_revisor",
            )
        ],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "revision_invalida"
    assert tienda.registro == []


def test_propuesta_vacia():
    estado, modelos, _ = ejecutar(
        ["   "],
        [],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "respuesta_no_revisable"
    assert not modelos["revisor"].invocaciones


def test_propuesta_truncada():
    estado, modelos, _ = ejecutar(
        [
            AIMessage(
                content="Respuesta incompleta",
                response_metadata={
                    "stop_reason": "max_tokens"
                },
            )
        ],
        [],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "respuesta_no_revisable"
    assert not modelos["revisor"].invocaciones


def test_sin_correcciones():
    estado, _, _ = ejecutar(
        [PROPUESTA],
        [RECHAZO],
        max_reviews=0,
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "revision_no_aprobada"
    assert estado["correcciones_realizadas"] == 0


def test_fallo_clasificador():
    estado, modelos, _ = ejecutar(
        [],
        [],
        clasificador=[
            RuntimeError("Fallo simulado")
        ],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "clasificador:RuntimeError"
    assert not modelos["especialista"].invocaciones
    assert not modelos["revisor"].invocaciones


def test_fallo_especialista():
    estado, modelos, _ = ejecutar(
        [RuntimeError("Fallo simulado")],
        [],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "especialista:RuntimeError"
    assert not modelos["revisor"].invocaciones


def test_incidencia_no_duplicada():
    estado, modelos, tienda = ejecutar(
        [
            llamada(
                "consultar_pedido",
                {"pedido_id": "1236"},
                "call_pedido",
            ),
            llamada(
                "buscar_faq",
                {"tema": "devoluciones"},
                "call_faq",
            ),
            llamada(
                "abrir_incidencia",
                {
                    "pedido_id": "1236",
                    "motivo": "Devolucion",
                },
                "call_incidencia",
            ),
            "Incidencia INC-0001 abierta.",
            "INC-0001 pendiente de revision humana.",
        ],
        [RECHAZO, APROBACION],
        clasificador=["devolucion"],
        consulta="Quiero devolver el pedido 1236.",
    )

    assert estado["error"] is None
    assert estado["correcciones_realizadas"] == 1
    assert len(tienda.incidencias) == 1
    assert len(tienda.registro) == 3

    assert "INC-0001" in estado["respuesta"]

    assert not modelos["especialista"].invocaciones[
        -1
    ]["con_herramientas"]


def test_transferencia_evidencias():
    estado, modelos, tienda = ejecutar(
        [
            llamada(
                "consultar_pedido",
                {"pedido_id": "1234"},
                "call_pedido",
            ),
            PROPUESTA,
            CORREGIDA,
        ],
        [RECHAZO, APROBACION],
        clasificador=["pedido"],
        consulta="Donde esta mi pedido 1234?",
    )

    assert estado["respuesta"] == CORREGIDA
    assert len(tienda.registro) == 1

    revision = modelos["revisor"].invocaciones[0]

    contexto_revision = json.loads(
        revision["mensajes"][-1].content
    )

    assert contexto_revision["categoria"] == "pedido"

    assert contexto_revision[
        "respuesta_propuesta"
    ] == PROPUESTA

    assert contexto_revision[
        "evidencias_herramientas"
    ] == tienda.registro

    correccion = modelos[
        "especialista"
    ].invocaciones[-1]

    contexto_correccion = json.loads(
        correccion["mensajes"][-1].content
    )

    assert contexto_correccion[
        "respuesta_anterior"
    ] == PROPUESTA

    assert contexto_correccion[
        "comentarios_revision"
    ] == "Corrige la respuesta."

    assert contexto_correccion[
        "operaciones_previas"
    ] == tienda.registro


def test_modo_basico():
    estado, modelos, _ = ejecutar(
        [PROPUESTA],
        [],
        con_revisor=False,
    )

    assert estado["respuesta"] == PROPUESTA
    assert estado["error"] is None
    assert not modelos["revisor"].invocaciones


def test_limite_configuracion_invalido():
    config = replace(
        Settings(api_key="offline-test-key"),
        max_reviews=2,
    )

    with pytest.raises(ValueError):
        construir_grafo(
            config,
            tienda=Tienda(),
            modelos=(
                ModeloSimulado([]),
                ModeloSimulado([]),
            ),
            con_revisor=True,
            modelo_revisor=ModeloSimulado([]),
        )


# Robustez: conservación de efectos secundarios.


@pytest.mark.parametrize(
    "caso,revisiones,correcciones,error,numero_correcciones",
    [
        (
            "invalida",
            ["Texto sin JSON"],
            [],
            "revision_invalida",
            0,
        ),
        (
            "rechazo",
            [RECHAZO, RECHAZO],
            [CORREGIDA],
            "revision_no_aprobada",
            1,
        ),
        (
            "excepcion_revisor",
            [RuntimeError("Fallo simulado")],
            [],
            "revisor:RuntimeError",
            0,
        ),
        (
            "excepcion_correccion",
            [RECHAZO],
            [RuntimeError("Fallo simulado")],
            "correccion:RuntimeError",
            1,
        ),
        (
            "segunda_invalida",
            [RECHAZO, "Texto sin JSON"],
            [CORREGIDA],
            "revision_invalida",
            1,
        ),
        (
            "aprobacion",
            [APROBACION],
            [],
            None,
            0,
        ),
    ],
)
def test_efectos_secundarios_langgraph(
    monkeypatch,
    bloquear_red,
    caso,
    revisiones,
    correcciones,
    error,
    numero_correcciones,
):
    from multiagent.seguridad import (
        respuesta_segura_con_incidencias,
    )


    propuesta = (
        "INC-0001 registrada. "
        "Pendiente de revision humana."
    )

    especialista = [
        llamada(
            "consultar_pedido",
            {"pedido_id": "1236"},
            "call-efecto-pedido",
        ),
        llamada(
            "buscar_faq",
            {"tema": "devoluciones"},
            "call-efecto-faq",
        ),
        llamada(
            "abrir_incidencia",
            {
                "pedido_id": "1236",
                "motivo": "Solicitud de devolucion",
            },
            "call-efecto-incidencia",
        ),
        propuesta,
        *correcciones,
    ]

    estado, modelos, tienda = ejecutar(
        especialista,
        revisiones,
        clasificador=["devolucion"],
        consulta="Quiero devolver el pedido 1236.",
    )

    assert estado["error"] == error

    assert (
        estado["correcciones_realizadas"]
        == numero_correcciones
    )

    assert len(tienda.incidencias) == 1
    assert len(tienda.registro) == 3

    assert estado["incidencias"] == tienda.incidencias
    assert estado["herramientas"] == tienda.registro

    assert [
        h["nombre"] for h in tienda.registro
    ] == [
        "consultar_pedido",
        "buscar_faq",
        "abrir_incidencia",
    ]

    assert tienda.incidencias[0]["numero"] == "INC-0001"
    assert tienda.incidencias[0]["pedido_id"] == "1236"

    if error is None:
        assert estado["respuesta"] == propuesta
    else:
        assert estado["respuesta"] == (
            respuesta_segura_con_incidencias(
                tienda.incidencias
            )
        )

        assert estado["respuesta"].startswith(
            RESPUESTA_SEGURA
        )

        assert "pedido 1236" in estado["respuesta"]
        assert "pendientes de revisión humana" in (
            estado["respuesta"]
        )

        assert "no implica la aprobación" in (
            estado["respuesta"]
        )

    assert estado["respuesta"].count("INC-0001") == 1

    assert len(
        modelos["revisor"].invocaciones
    ) == len(revisiones)

    invocaciones = modelos["especialista"].invocaciones

    assert len(invocaciones) == 4 + numero_correcciones

    assert all(
        i["con_herramientas"]
        for i in invocaciones[:4]
    )

    assert all(
        not i["con_herramientas"]
        for i in invocaciones[4:]
    )
