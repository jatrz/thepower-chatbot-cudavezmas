"""Pruebas offline del adaptador nativo de revision CrewAI."""

import json
import socket

from contextlib import contextmanager
from unittest.mock import patch

import anthropic
import httpx2
import pytest

from crewai import Agent, Task, Crew, Process

from multiagent.settings import Settings

from multiagent.revision import (
    esquema_revision,
    decidir_revision,
)

from multiagent.revisor_crewai import (
    RevisorAnthropic,
    crear_revisor,
)


CONFIG = Settings(api_key="offline-test-key")

MENSAJES = [
    {
        "role": "system",
        "content": "Revisa y devuelve exclusivamente JSON.",
    },
    {
        "role": "user",
        "content": "Respuesta de prueba.",
    },
]

APROBACION = '{"aprobada": true, "comentarios": ""}'

RECHAZO = (
    '{"aprobada": false, '
    '"comentarios": "Eliminar promesa no acreditada."}'
)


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


@contextmanager
def transporte_simulado(respuestas):
    pendientes = list(respuestas)
    peticiones = []

    def responder(request):
        datos = json.loads(request.content)

        if request.url.path.endswith("/count_tokens"):
            return httpx2.Response(
                200,
                json={"input_tokens": 100},
            )

        assert request.url.path.endswith("/messages")
        assert pendientes, "Generacion inesperada"

        peticiones.append(datos)

        texto, motivo = pendientes.pop(0)

        return httpx2.Response(
            200,
            json={
                "id": f"msg_test_{len(peticiones)}",
                "type": "message",
                "role": "assistant",
                "model": CONFIG.reviewer_model,
                "content": [
                    {
                        "type": "text",
                        "text": texto,
                    }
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

            with patch.object(
                RevisorAnthropic,
                "_get_sync_client",
                return_value=cliente,
            ):
                yield peticiones

    assert not pendientes


def comprobar_payload(payload):
    assert payload["model"] == CONFIG.reviewer_model
    assert payload["max_tokens"] == 1024
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["stream"] is False
    assert not payload.get("tools")
    assert not payload.get("tool_choice")
    assert "output_format" not in payload

    assert payload["output_config"] == {
        "format": {
            "type": "json_schema",
            "schema": esquema_revision(),
        },
    }


def test_configuracion_inicial():
    modelo = crear_revisor(CONFIG)

    assert isinstance(modelo, RevisorAnthropic)
    assert modelo.response_format is None
    assert modelo.ultimo_stop_reason is None
    assert modelo.max_tokens == 1024

    assert not modelo.validar_salida(
        APROBACION
    ).valida


@pytest.mark.parametrize(
    "argumentos",
    [
        {"tools": [{"name": "no_permitida"}]},
        {"available_functions": {"f": lambda: None}},
    ],
)
def test_bloqueo_herramientas(argumentos):
    modelo = crear_revisor(CONFIG)

    with pytest.raises(ValueError):
        modelo._prepare_completion_params(
            MENSAJES,
            **argumentos,
        )


@pytest.mark.parametrize(
    "argumentos",
    [
        {"params": {"tools": [{"name": "f"}]}},
        {"params": {"tool_choice": {"type": "any"}}},
        {"params": {"stream": True}},
        {
            "params": {},
            "available_functions": {"f": lambda: None},
        },
        {
            "params": {},
            "response_model": dict,
        },
    ],
)
def test_bloqueo_configuracion_insegura(argumentos):
    modelo = crear_revisor(CONFIG)

    with pytest.raises(ValueError):
        modelo._handle_completion(**argumentos)


CASOS = [
    (
        APROBACION,
        "end_turn",
        True,
        True,
        "entregar",
    ),
    (
        RECHAZO,
        "end_turn",
        True,
        False,
        "corregir",
    ),
    (
        APROBACION,
        "max_tokens",
        False,
        False,
        "salida_segura",
    ),
    (
        '{"aprobada": "true", "comentarios": ""}',
        "end_turn",
        False,
        False,
        "salida_segura",
    ),
    (
        '{"aprobada": true}',
        "end_turn",
        False,
        False,
        "salida_segura",
    ),
    (
        '{"aprobada": false, "comentarios": ""}',
        "end_turn",
        False,
        False,
        "salida_segura",
    ),
    (
        '{"aprobada": true, "comentarios": "Corregir"}',
        "end_turn",
        False,
        False,
        "salida_segura",
    ),
    (
        APROBACION,
        "stop_sequence",
        False,
        False,
        "salida_segura",
    ),
]


@pytest.mark.parametrize(
    "texto,motivo,valida,aprobada,accion",
    CASOS,
)
def test_respuesta_http(
    texto,
    motivo,
    valida,
    aprobada,
    accion,
):
    modelo = crear_revisor(CONFIG)

    with transporte_simulado(
        [(texto, motivo)]
    ) as peticiones:

        salida = modelo.call(
            messages=MENSAJES,
            tools=None,
        )

    assert len(peticiones) == 1

    comprobar_payload(peticiones[0])

    assert modelo.ultimo_stop_reason == motivo

    revision = modelo.validar_salida(salida)

    assert revision.valida is valida
    assert revision.aprobada is aprobada

    assert decidir_revision(
        revision,
        0,
        CONFIG.max_reviews,
    ) == accion

    uso = modelo.get_token_usage_summary()

    assert uso.prompt_tokens == 100
    assert uso.completion_tokens == 30
    assert uso.total_tokens == 130
    assert uso.successful_requests == 1


def test_acumulacion_y_aislamiento():
    primero = crear_revisor(CONFIG)
    segundo = crear_revisor(CONFIG)

    assert primero is not segundo

    respuestas = [
        (RECHAZO, "end_turn"),
        (APROBACION, "end_turn"),
        (APROBACION, "max_tokens"),
    ]

    with transporte_simulado(
        respuestas
    ) as peticiones:

        for texto, motivo in respuestas:
            salida = primero.call(
                messages=MENSAJES,
                tools=None,
            )

            assert primero.ultimo_stop_reason == motivo

            revision = primero.validar_salida(salida)

            assert revision.valida is (
                motivo == "end_turn"
            )

    assert len(peticiones) == 3

    uso = primero.get_token_usage_summary()

    assert uso.prompt_tokens == 300
    assert uso.completion_tokens == 90
    assert uso.total_tokens == 390
    assert uso.successful_requests == 3

    assert segundo.ultimo_stop_reason is None

    assert (
        segundo.get_token_usage_summary().total_tokens
        == 0
    )


@pytest.mark.parametrize(
    "texto,motivo,valida,aprobada,accion",
    CASOS[:4],
)
def test_ejecutor_real_crewai(
    texto,
    motivo,
    valida,
    aprobada,
    accion,
):
    modelo = crear_revisor(CONFIG)

    agente = Agent(
        role="Revisor de calidad",
        goal="Verificar la respuesta",
        backstory="Devuelve exclusivamente JSON.",
        llm=modelo,
        tools=[],
        allow_delegation=False,
        allow_code_execution=False,
        max_iter=1,
        max_retry_limit=0,
        cache=False,
        memory=False,
        planning=False,
        reasoning=False,
        verbose=False,
    )

    tarea = Task(
        name="revisar",
        description=(
            "Revisa estos datos: {entrada_json}"
        ),
        expected_output=(
            "Objeto JSON con aprobada y comentarios."
        ),
        agent=agente,
        tools=[],
        markdown=False,
    )

    equipo = Crew(
        agents=[agente],
        tasks=[tarea],
        process=Process.sequential,
        memory=False,
        cache=False,
        planning=False,
        verbose=False,
        tracing=False,
        share_crew=False,
        checkpoint=False,
    )

    entrada = json.dumps({
        "consulta": "Devolver pedido 1236",
        "propuesta": "Respuesta de prueba",
        "evidencia": "INC-0001 pendiente de revision",
    })

    with transporte_simulado(
        [(texto, motivo)]
    ) as peticiones:

        salida = equipo.kickoff(
            inputs={"entrada_json": entrada}
        ).raw

    assert agente.llm is modelo
    assert len(peticiones) == 1
    assert salida == texto

    comprobar_payload(peticiones[0])

    contenido = json.dumps(
        peticiones[0]["messages"],
        ensure_ascii=False,
    )

    assert "Devolver pedido 1236" in contenido
    assert "Respuesta de prueba" in contenido
    assert "INC-0001 pendiente de revision" in contenido

    assert modelo.ultimo_stop_reason == motivo

    revision = modelo.validar_salida(salida)

    assert revision.valida is valida
    assert revision.aprobada is aprobada

    assert decidir_revision(
        revision,
        0,
        CONFIG.max_reviews,
    ) == accion

    uso = modelo.get_token_usage_summary()

    assert uso.total_tokens == 130
    assert uso.successful_requests == 1
