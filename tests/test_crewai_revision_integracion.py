"""Integracion offline del ciclo de revision de CrewAI."""

import json
import socket

from dataclasses import replace

import anthropic
import httpx2
import pytest

from crewai.llms.providers.anthropic.completion import (
    AnthropicCompletion,
)

import equipo_crewai as modulo

from multiagent.observabilidad import Observabilidad
from multiagent.settings import Settings
from multiagent.revisor_crewai import RevisorAnthropic


CONFIG = Settings(api_key="offline-test-key")

CONSULTA = (
    "Quiero devolver el Atlas 16 "
    "del pedido 1236, no me convence."
)

PROPUESTA = (
    "La devolucion requiere que el producto "
    "este sin usar y dentro de los 30 dias."
)

CORREGIDA = (
    "Puedes solicitar la devolucion dentro "
    "de los 30 dias desde la entrega, "
    "siempre que el producto este sin usar."
)

APROBACION = '{"aprobada": true, "comentarios": ""}'

RECHAZO = (
    '{"aprobada": false, '
    '"comentarios": "Precisar las condiciones."}'
)

INVALIDA = '{"aprobada": "true", "comentarios": ""}'


@pytest.fixture(autouse=True)
def bloquear_red(monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("Acceso real a red bloqueado")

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


def ejecutar(
    monkeypatch,
    respuestas_revisor,
    *,
    correccion=CORREGIDA,
    propuesta=PROPUESTA,
    categoria="devolucion",
    max_correcciones=1,
    avanzado=True,
    crear_incidencia=False,
):
    config = replace(
        CONFIG,
        max_reviews=max_correcciones,
    )

    equipo, control, tienda, modelos = (
        modulo.construir_equipo(config)
    )

    clasificador, especialista = modelos

    revisor = modulo.crear_revisor(config)

    llamadas = []
    peticiones = []
    pendientes = list(respuestas_revisor)

    usos = {
        "clasificador": 0,
        "especialista": 0,
    }

    def construir(
        config_recibida,
        tienda_recibida=None,
        modelos_recibidos=None,
        observabilidad=None,
    ):
        assert config_recibida == config
        assert tienda_recibida is None
        assert modelos_recibidos is None
        assert isinstance(observabilidad, Observabilidad)
        assert observabilidad.estado.solicitado is False
        assert (
            observabilidad.estado_publico[
                "exportacion_confirmada"
            ]
            is False
        )
        return equipo, control, tienda, modelos

    monkeypatch.setattr(
        modulo,
        "construir_equipo",
        construir,
    )

    def obtener_revisor(config_recibida):
        assert avanzado
        return revisor

    monkeypatch.setattr(
        modulo,
        "crear_revisor",
        obtener_revisor,
    )

    def llamada_simulada(
        self,
        messages,
        *args,
        **kwargs,
    ):
        self._ultimo_stop_reason = "end_turn"

        herramientas = kwargs.get("tools") or []

        if self is clasificador:
            llamadas.append({
                "rol": "clasificador",
                "herramientas": herramientas,
            })

            usos["clasificador"] += 1

            if isinstance(categoria, Exception):
                raise categoria

            return categoria

        assert self is especialista

        usos["especialista"] += 1

        primera = usos["especialista"] == 1

        llamadas.append({
            "rol": (
                "especialista"
                if primera
                else "correccion"
            ),
            "herramientas": herramientas,
            "mensajes": json.dumps(
                messages,
                ensure_ascii=False,
                default=str,
            ),
        })

        if primera:
            if isinstance(propuesta, Exception):
                raise propuesta

            if crear_incidencia:
                tienda.consultar_pedido("1236")
                tienda.buscar_faq("devoluciones")

                tienda.abrir_incidencia(
                    "1236",
                    "Solicitud de devolucion.",
                )

            return propuesta

        if isinstance(correccion, Exception):
            raise correccion

        return correccion

    monkeypatch.setattr(
        AnthropicCompletion,
        "call",
        llamada_simulada,
    )

    # El revisor conserva su implementacion nativa.
    # Se restaura su metodo call mediante una referencia
    # capturada antes de sustituir el metodo de la base.
    monkeypatch.setattr(
        RevisorAnthropic,
        "call",
        CALL_NATIVO,
    )

    obtener_uso_original = modulo.obtener_uso_modelo

    def obtener_uso(modelo):
        if modelo is revisor:
            return obtener_uso_original(modelo)

        rol = (
            "clasificador"
            if modelo is clasificador
            else "especialista"
        )

        n = usos[rol]

        return {
            "prompt_tokens": 100 * n,
            "completion_tokens": 30 * n,
            "total_tokens": 130 * n,
            "cached_prompt_tokens": 0,
            "cache_creation_tokens": 0,
            "reasoning_tokens": 0,
            "successful_requests": n,
        }

    monkeypatch.setattr(
        modulo,
        "obtener_uso_modelo",
        obtener_uso,
    )

    def responder(request):
        datos = json.loads(request.content)

        if request.url.path.endswith("/count_tokens"):
            return httpx2.Response(
                200,
                json={"input_tokens": 100},
            )

        assert request.url.path.endswith("/messages")
        assert pendientes, "Revision inesperada"

        assert not datos.get("tools")
        assert not datos.get("tool_choice")

        assert datos["thinking"] == {
            "type": "disabled",
        }

        assert datos["output_config"]["format"][
            "type"
        ] == "json_schema"

        peticiones.append(datos)

        llamadas.append({
            "rol": "revisor",
            "herramientas": [],
        })

        respuesta = pendientes.pop(0)

        if isinstance(respuesta, Exception):
            raise respuesta

        texto, motivo = respuesta

        return httpx2.Response(
            200,
            json={
                "id": f"msg_revision_{len(peticiones)}",
                "type": "message",
                "role": "assistant",
                "model": config.reviewer_model,
                "content": [
                    {"type": "text", "text": texto}
                ],
                "stop_reason": motivo,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 30,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            },
        )

    with httpx2.Client(
        transport=httpx2.MockTransport(responder)
    ) as http:

        with anthropic.Anthropic(
            api_key="offline-test-key",
            max_retries=0,
            http_client=http,
        ) as cliente:

            monkeypatch.setattr(
                RevisorAnthropic,
                "_get_sync_client",
                lambda self: cliente,
            )

            resultado = modulo.atender(
                CONSULTA,
                config=config,
                con_revisor=avanzado,
            )

    assert not pendientes

    assert resultado["metricas_error"] is None

    return resultado, llamadas, peticiones


CALL_NATIVO = RevisorAnthropic.call


def roles(llamadas):
    return [llamada["rol"] for llamada in llamadas]


def test_aprobacion_directa(monkeypatch):
    resultado, llamadas, _ = ejecutar(
        monkeypatch,
        [(APROBACION, "end_turn")],
    )

    assert resultado["error"] is None
    assert resultado["respuesta"] == PROPUESTA
    assert resultado["categoria"] == "devolucion"
    assert resultado["clasificacion_valida"] is True
    assert resultado["revisor_habilitado"] is True
    assert resultado["correcciones_realizadas"] == 0

    assert len(resultado["revisiones"]) == 1
    assert resultado["revisiones"][0]["accion"] == "entregar"

    assert roles(llamadas) == [
        "clasificador",
        "especialista",
        "revisor",
    ]


def test_rechazo_correccion_aprobacion(monkeypatch):
    resultado, llamadas, peticiones = ejecutar(
        monkeypatch,
        [
            (RECHAZO, "end_turn"),
            (APROBACION, "end_turn"),
        ],
    )

    assert resultado["error"] is None
    assert resultado["respuesta"] == CORREGIDA
    assert resultado["correcciones_realizadas"] == 1

    assert [
        r["accion"] for r in resultado["revisiones"]
    ] == ["corregir", "entregar"]

    assert roles(llamadas) == [
        "clasificador",
        "especialista",
        "revisor",
        "correccion",
        "revisor",
    ]

    assert not llamadas[3]["herramientas"]

    assert "Precisar las condiciones." in (
        llamadas[3]["mensajes"]
    )

    assert PROPUESTA in llamadas[3]["mensajes"]

    assert CORREGIDA in json.dumps(
        peticiones[1]["messages"],
        ensure_ascii=False,
    )


def test_doble_rechazo(monkeypatch):
    resultado, llamadas, _ = ejecutar(
        monkeypatch,
        [
            (RECHAZO, "end_turn"),
            (RECHAZO, "end_turn"),
        ],
    )

    assert resultado["error"] == "revision_no_aprobada"
    assert resultado["respuesta"] == modulo.RESPUESTA_SEGURA
    assert resultado["correcciones_realizadas"] == 1
    assert len(resultado["revisiones"]) == 2

    assert roles(llamadas).count("correccion") == 1

    assert resultado["revisiones"][-1][
        "accion"
    ] == "salida_segura"


@pytest.mark.parametrize(
    "texto,motivo",
    [
        (INVALIDA, "end_turn"),
        (APROBACION, "max_tokens"),
        (APROBACION, "stop_sequence"),
    ],
)
def test_revision_invalida(monkeypatch, texto, motivo):
    resultado, llamadas, _ = ejecutar(
        monkeypatch,
        [(texto, motivo)],
    )

    assert resultado["error"] == "revision_invalida"
    assert resultado["respuesta"] == modulo.RESPUESTA_SEGURA
    assert resultado["correcciones_realizadas"] == 0
    assert len(resultado["revisiones"]) == 1

    assert not resultado["revisiones"][0]["valida"]

    assert resultado["revisiones"][0]["diagnostico"][
        "stop_reason"
    ] == motivo

    assert "correccion" not in roles(llamadas)


def test_segunda_revision_invalida(monkeypatch):
    resultado, _, _ = ejecutar(
        monkeypatch,
        [
            (RECHAZO, "end_turn"),
            (INVALIDA, "end_turn"),
        ],
    )

    assert resultado["error"] == "revision_invalida"
    assert resultado["correcciones_realizadas"] == 1
    assert len(resultado["revisiones"]) == 2
    assert resultado["respuesta"] == modulo.RESPUESTA_SEGURA


def test_limite_cero(monkeypatch):
    resultado, llamadas, _ = ejecutar(
        monkeypatch,
        [(RECHAZO, "end_turn")],
        max_correcciones=0,
    )

    assert resultado["error"] == "revision_no_aprobada"
    assert resultado["correcciones_realizadas"] == 0
    assert "correccion" not in roles(llamadas)


def test_excepcion_revisor(monkeypatch):
    resultado, _, _ = ejecutar(
        monkeypatch,
        [RuntimeError("Fallo simulado")],
    )

    assert resultado["error"].startswith("revisor:")
    assert resultado["respuesta"] == modulo.RESPUESTA_SEGURA
    assert resultado["correcciones_realizadas"] == 0
    assert not resultado["revisiones"][0]["valida"]


def test_excepcion_correccion(monkeypatch):
    resultado, _, _ = ejecutar(
        monkeypatch,
        [(RECHAZO, "end_turn")],
        correccion=RuntimeError("Fallo simulado"),
    )

    assert resultado["error"].startswith("correccion:")
    assert resultado["respuesta"] == modulo.RESPUESTA_SEGURA
    assert resultado["correcciones_realizadas"] == 1
    assert len(resultado["revisiones"]) == 1


def test_correccion_vacia(monkeypatch):
    resultado, _, _ = ejecutar(
        monkeypatch,
        [(RECHAZO, "end_turn")],
        correccion="",
    )

    assert resultado["error"].startswith("correccion:")
    assert resultado["respuesta"] == modulo.RESPUESTA_SEGURA


def test_excepcion_clasificador(monkeypatch):
    resultado, llamadas, _ = ejecutar(
        monkeypatch,
        [],
        categoria=RuntimeError("Fallo simulado"),
    )

    assert resultado["error"] is not None
    assert resultado["respuesta"] == modulo.RESPUESTA_SEGURA
    assert resultado["revisiones"] == []

    assert "especialista" not in roles(llamadas)
    assert "revisor" not in roles(llamadas)


def test_excepcion_especialista(monkeypatch):
    resultado, llamadas, _ = ejecutar(
        monkeypatch,
        [],
        propuesta=RuntimeError("Fallo simulado"),
    )

    assert resultado["error"] is not None
    assert resultado["respuesta"] == modulo.RESPUESTA_SEGURA
    assert resultado["revisiones"] == []

    assert "revisor" not in roles(llamadas)


def test_incidencia_no_duplicada(monkeypatch):
    resultado, llamadas, peticiones = ejecutar(
        monkeypatch,
        [
            (RECHAZO, "end_turn"),
            (APROBACION, "end_turn"),
        ],
        crear_incidencia=True,
    )

    assert resultado["error"] is None
    assert len(resultado["incidencias"]) == 1

    assert resultado["incidencias"][0][
        "numero"
    ] == "INC-0001"

    assert [
        h["nombre"] for h in resultado["herramientas"]
    ] == [
        "consultar_pedido",
        "buscar_faq",
        "abrir_incidencia",
    ]

    assert not llamadas[3]["herramientas"]

    assert "INC-0001" in llamadas[3]["mensajes"]

    for peticion in peticiones:
        contexto = json.dumps(
            peticion["messages"],
            ensure_ascii=False,
        )

        assert "INC-0001" in contexto
        assert "1236" in contexto
        assert "devoluciones" in contexto


def test_metricas_por_agente_y_modelo(monkeypatch):
    resultado, _, _ = ejecutar(
        monkeypatch,
        [
            (RECHAZO, "end_turn"),
            (APROBACION, "end_turn"),
        ],
    )

    agentes = resultado["uso_agentes"]
    modelos = resultado["uso_modelos"]

    assert agentes["clasificador"]["total_tokens"] == 130
    assert agentes["especialista"]["total_tokens"] == 260
    assert agentes["revisor"]["total_tokens"] == 260

    assert modelos[CONFIG.classifier_model][
        "total_tokens"
    ] == 390

    assert modelos[CONFIG.specialist_model][
        "total_tokens"
    ] == 260

    assert sum(
        u["total_tokens"] for u in agentes.values()
    ) == sum(
        u["total_tokens"] for u in modelos.values()
    ) == 650

    for revision in resultado["revisiones"]:
        assert revision["diagnostico"]["uso"][
            "total_tokens"
        ] == 130

        assert revision["diagnostico"]["uso"][
            "successful_requests"
        ] == 1


def test_modo_basico(monkeypatch):
    resultado, llamadas, _ = ejecutar(
        monkeypatch,
        [],
        avanzado=False,
    )

    assert resultado["error"] is None
    assert resultado["revisor_habilitado"] is False
    assert resultado["revisiones"] == []
    assert resultado["correcciones_realizadas"] == 0

    assert "revisor" not in resultado["uso_agentes"]

    assert roles(llamadas) == [
        "clasificador",
        "especialista",
    ]


@pytest.mark.parametrize("limite", [-1, 2, True])
def test_limite_invalido(limite):
    config = replace(
        CONFIG,
        max_reviews=limite,
    )

    with pytest.raises(ValueError):
        modulo.atender(
            CONSULTA,
            config=config,
            con_revisor=True,
        )


# Robustez: conservación de efectos secundarios.


@pytest.mark.parametrize(
    "caso,revisiones,correccion,error,numero_correcciones",
    [
        (
            "invalida",
            [(INVALIDA, "end_turn")],
            CORREGIDA,
            "revision_invalida",
            0,
        ),
        (
            "rechazo",
            [
                (RECHAZO, "end_turn"),
                (RECHAZO, "end_turn"),
            ],
            CORREGIDA,
            "revision_no_aprobada",
            1,
        ),
        (
            "excepcion_revisor",
            [RuntimeError("Fallo simulado")],
            CORREGIDA,
            "revisor:",
            0,
        ),
        (
            "excepcion_correccion",
            [(RECHAZO, "end_turn")],
            RuntimeError("Fallo simulado"),
            "correccion:",
            1,
        ),
        (
            "segunda_invalida",
            [
                (RECHAZO, "end_turn"),
                (INVALIDA, "end_turn"),
            ],
            CORREGIDA,
            "revision_invalida",
            1,
        ),
        (
            "aprobacion",
            [(APROBACION, "end_turn")],
            CORREGIDA,
            None,
            0,
        ),
    ],
)
def test_efectos_secundarios_crewai(
    monkeypatch,
    bloquear_red,
    caso,
    revisiones,
    correccion,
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

    resultado, llamadas, peticiones = ejecutar(
        monkeypatch,
        revisiones,
        propuesta=propuesta,
        correccion=correccion,
        crear_incidencia=True,
    )

    if error is not None and error.endswith(":"):
        assert resultado["error"].startswith(error)
    else:
        assert resultado["error"] == error

    assert (
        resultado["correcciones_realizadas"]
        == numero_correcciones
    )

    assert len(resultado["incidencias"]) == 1
    assert len(resultado["herramientas"]) == 3

    assert resultado["incidencias"][0]["numero"] == (
        "INC-0001"
    )

    assert resultado["incidencias"][0]["pedido_id"] == (
        "1236"
    )

    assert [
        h["nombre"] for h in resultado["herramientas"]
    ] == [
        "consultar_pedido",
        "buscar_faq",
        "abrir_incidencia",
    ]

    if error is None:
        assert resultado["respuesta"] == propuesta
    else:
        assert resultado["respuesta"] == (
            respuesta_segura_con_incidencias(
                resultado["incidencias"]
            )
        )

        assert resultado["respuesta"].startswith(
            modulo.RESPUESTA_SEGURA
        )

        assert "pedido 1236" in resultado["respuesta"]

        assert "pendientes de revisión humana" in (
            resultado["respuesta"]
        )

        assert "no implica la aprobación" in (
            resultado["respuesta"]
        )

    assert resultado["respuesta"].count("INC-0001") == 1

    assert roles(llamadas).count("clasificador") == 1
    assert roles(llamadas).count("especialista") == 1

    assert roles(llamadas).count("correccion") == (
        numero_correcciones
    )

    assert len(peticiones) == len(revisiones)

    assert all(
        not llamada["herramientas"]
        for llamada in llamadas
        if llamada["rol"] in ("revisor", "correccion")
    )
