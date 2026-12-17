"""Pruebas deterministas de reintentos HTTP y recuperacion."""

import json
import socket
import sqlite3
import anthropic
import httpx2
import pytest

from langchain_anthropic import ChatAnthropic

from equipo_langgraph import crear_modelos
from equipo_langgraph import crear_revisor as crear_revisor_langgraph
from equipo_langgraph import construir_grafo
from equipo_crewai import crear_modelos as crear_modelos_crewai
from equipo_crewai import construir_equipo
from crewai.llms.providers.anthropic.completion import (
    AnthropicCompletion,
)
from multiagent.errores import clasificar_error_proveedor
from multiagent.revisor_crewai import crear_revisor
from multiagent.settings import Settings
from multiagent.tienda import Tienda
from langchain_core.messages import AIMessage


CONFIG = Settings(api_key="offline-test-key")


@pytest.fixture(autouse=True)
def bloquear_red(monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("Acceso real a red bloqueado")

    monkeypatch.setattr(socket.socket, "connect", prohibido)
    monkeypatch.setattr(socket.socket, "connect_ex", prohibido)


def respuesta_exito():
    return httpx2.Response(
        200,
        json={
            "id": "msg_reintento",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": [{"type": "text", "text": "pedido"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 10,
                "output_tokens": 2,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
        },
    )


def respuesta_error(status_code):
    nombres = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        422: "invalid_request_error",
        429: "rate_limit_error",
        500: "api_error",
        503: "api_error",
        529: "overloaded_error",
        408: "api_error",
        409: "api_error",
    }

    return httpx2.Response(
        status_code,
        json={
            "type": "error",
            "error": {
                "type": nombres[status_code],
                "message": "Respuesta simulada",
            },
        },
    )


def llamar_cliente(respuestas):
    pendientes = list(respuestas)
    intentos = []

    def responder(request):
        intentos.append(request)

        if pendientes:
            respuesta = pendientes.pop(0)
        else:
            respuesta = respuesta_exito()

        if isinstance(respuesta, Exception):
            raise respuesta

        return respuesta

    transport = httpx2.MockTransport(responder)

    with httpx2.Client(transport=transport) as http:
        with anthropic.Anthropic(
            api_key="offline-test-key",
            max_retries=1,
            http_client=http,
        ) as cliente:
            cliente._calculate_retry_timeout = (
                lambda *args, **kwargs: 0.0
            )

            try:
                resultado = cliente.messages.create(
                    model="claude-test",
                    max_tokens=64,
                    messages=[{
                        "role": "user",
                        "content": "Prueba",
                    }],
                )

                return resultado, len(intentos)

            except anthropic.APIStatusError as exc:
                assert clasificar_error_proveedor(exc) in (
                    "transitorio",
                    "permanente",
                    "configuracion",
                )

                return exc, len(intentos)

            except (
                anthropic.APIConnectionError,
                anthropic.APITimeoutError,
            ) as exc:
                assert clasificar_error_proveedor(exc) in (
                    "conexion",
                    "timeout",
                )

                return exc, len(intentos)


@pytest.mark.parametrize(
    "status_code",
    [408, 409, 429, 500, 503, 529],
)
def test_status_transitorio_follow_success(status_code):
    resultado, intentos = llamar_cliente([
        respuesta_error(status_code),
        respuesta_exito(),
    ])

    assert intentos == 2
    assert resultado.stop_reason == "end_turn"


@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404, 422],
)
def test_status_permanente_sin_reintento(status_code):
    resultado, intentos = llamar_cliente([
        respuesta_error(status_code),
        respuesta_exito(),
    ])

    assert intentos == 1
    assert isinstance(resultado, anthropic.APIStatusError)
    assert clasificar_error_proveedor(resultado) in (
        "permanente",
        "configuracion",
    )


@pytest.mark.parametrize(
    "excepcion",
    [
        httpx2.ConnectError("conexion simulada"),
        httpx2.TimeoutException("timeout simulado"),
    ],
)
def test_transporte_reintentable_then_success(excepcion):
    resultado, intentos = llamar_cliente([
        excepcion,
        respuesta_exito(),
    ])

    assert intentos == 2
    assert resultado.stop_reason == "end_turn"


@pytest.mark.parametrize(
    "status_code",
    [429, 500, 503, 529],
)
def test_transitorio_persistente_agota_dos_intentos(status_code):
    resultado, intentos = llamar_cliente([
        respuesta_error(status_code),
        respuesta_error(status_code),
        respuesta_exito(),
    ])

    assert intentos == 2
    assert isinstance(resultado, anthropic.APIStatusError)


def test_retry_after_respetado_por_sdk():
    cliente = anthropic.Anthropic(
        api_key="offline-test-key",
        max_retries=1,
    )

    respuesta = httpx2.Response(
        429,
        headers={"retry-after-ms": "25"},
    )

    timeout = cliente._parse_retry_after_header(
        respuesta.headers
    )

    assert timeout == pytest.approx(0.025)


def test_wait_retry_after_seconds_interceptado(monkeypatch):
    import anthropic._base_client as base_client

    esperas = []
    monkeypatch.setattr(
        base_client.time,
        "sleep",
        esperas.append,
    )

    cliente = anthropic.Anthropic(
        api_key="offline-test-key",
        max_retries=1,
    )

    respuesta = httpx2.Response(
        429,
        headers={"retry-after": "1"},
        request=httpx2.Request(
            "POST",
            "https://offline.test/messages",
        ),
    )

    timeout = cliente._calculate_retry_timeout(
        1,
        type(
            "Options",
            (),
            {"get_max_retries": lambda self, d: 1},
        )(),
        respuesta.headers,
    )

    assert timeout == 1.0
    assert esperas == []


def test_wait_native_interceptado(monkeypatch):
    import anthropic._base_client as base_client

    cliente = anthropic.Anthropic(
        api_key="offline-test-key",
        max_retries=1,
    )

    respuesta = httpx2.Response(
        500,
        request=httpx2.Request(
            "POST",
            "https://offline.test/messages",
        ),
    )

    timeout = cliente._calculate_retry_timeout(
        1,
        type(
            "Options",
            (),
            {"get_max_retries": lambda self, d: 1},
        )(),
        respuesta.headers,
    )

    assert 0.0 <= timeout <= 1.0


@pytest.mark.parametrize(
    "headers,esperado",
    [
        ({"x-should-retry": "true"}, True),
        ({"x-should-retry": "false"}, False),
    ],
)
def test_header_should_retry(headers, esperado):
    cliente = anthropic.Anthropic(
        api_key="offline-test-key",
        max_retries=1,
    )

    respuesta = httpx2.Response(
        400,
        headers=headers,
    )

    assert cliente._should_retry(respuesta) is esperado


def test_wait_real_sdk_interceptado_sin_espera(monkeypatch):
    import anthropic._base_client as base_client

    esperas = []
    monkeypatch.setattr(
        base_client.time,
        "sleep",
        esperas.append,
    )

    pendientes = [
        httpx2.Response(
            429,
            headers={"retry-after-ms": "25"},
            json={
                "type": "error",
                "error": {
                    "type": "rate_limit_error",
                    "message": "limite",
                },
            },
        ),
        respuesta_exito(),
    ]

    def responder(request):
        return pendientes.pop(0)

    transport = httpx2.MockTransport(responder)

    with httpx2.Client(transport=transport) as http:
        with anthropic.Anthropic(
            api_key="offline-test-key",
            max_retries=1,
            http_client=http,
        ) as cliente:
            resultado = cliente.messages.create(
                model="claude-test",
                max_tokens=64,
                messages=[{
                    "role": "user",
                    "content": "Prueba",
                }],
            )

    assert resultado.stop_reason == "end_turn"
    assert esperas == [pytest.approx(0.025)]


def test_max_retries_transmitido_langgraph():
    clasificador, especialista = crear_modelos(CONFIG)
    revisor = crear_revisor_langgraph(CONFIG)

    for modelo in (clasificador, especialista, revisor):
        assert isinstance(modelo, ChatAnthropic)
        assert modelo.max_retries == 1
        assert modelo.default_request_timeout == 90.0
        assert float(modelo._client.timeout) == 90.0


def test_max_retries_transmitido_crewai():
    clasificador, especialista = crear_modelos_crewai(CONFIG)
    revisor = crear_revisor(CONFIG)

    for modelo in (clasificador, especialista, revisor):
        cliente = modelo._get_sync_client()
        assert cliente.max_retries == 1
        assert float(cliente.timeout) == 90.0


def test_fallo_recuperable_de_consulta():
    tienda = Tienda()
    original = tienda._original.consultar_pedido
    intentos = {"n": 0}

    def temporal(pedido_id):
        intentos["n"] += 1

        if intentos["n"] == 1:
            raise RuntimeError("Fallo temporal simulado")

        return original(pedido_id)

    tienda._original.consultar_pedido = temporal

    primero = tienda.consultar_pedido("1234")
    segundo = tienda.consultar_pedido("1234")

    assert primero.startswith("ERROR_HERRAMIENTA:")
    assert segundo and not segundo.startswith("ERROR_HERRAMIENTA:")
    assert tienda.registro[0]["error"] == "RuntimeError"
    assert tienda.registro[1]["error"] is None


def test_fallo_persistente_de_herramienta():
    tienda = Tienda()

    def persistente(pedido_id):
        raise RuntimeError("Fallo persistente simulado")

    tienda._original.consultar_pedido = persistente

    primero = tienda.consultar_pedido("1234")
    segundo = tienda.consultar_pedido("1234")

    assert primero.startswith("ERROR_HERRAMIENTA:")
    assert segundo.startswith("ERROR_HERRAMIENTA:")
    assert [r["error"] for r in tienda.registro] == [
        "RuntimeError",
        "RuntimeError",
    ]


@pytest.mark.parametrize(
    "status_code,clase,esperada",
    [
        (401, anthropic.AuthenticationError, "configuracion"),
        (403, anthropic.PermissionDeniedError, "configuracion"),
        (400, anthropic.BadRequestError, "permanente"),
        (422, anthropic.UnprocessableEntityError, "permanente"),
    ],
)
def test_clasificacion_sdk_saneada(
    status_code,
    clase,
    esperada,
):
    respuesta = httpx2.Response(
        status_code,
        request=httpx2.Request(
            "POST",
            "https://offline.test/messages",
        ),
        json={
            "type": "error",
            "error": {
                "type": "error",
                "message": "dato interno secreto",
            },
        },
    )

    exc = clase(
        "mensaje interno",
        response=respuesta,
        body={"error": {"message": "dato interno secreto"}},
    )

    categoria = clasificar_error_proveedor(exc)

    assert categoria == esperada
    assert "secreto" not in categoria


class ModeloLangGraphRecuperacion:
    def __init__(self, respuestas):
        self.respuestas = list(respuestas)
        self.herramientas = []

    def bind_tools(self, herramientas):
        self.herramientas = list(herramientas)
        return self

    def invoke(self, mensajes):
        return self.respuestas.pop(0)


def test_integracion_langgraph_recuperacion_temporal():
    tienda = Tienda()
    original = tienda._original.consultar_pedido
    intentos = {"n": 0}

    def temporal(pedido_id):
        intentos["n"] += 1

        if intentos["n"] == 1:
            raise RuntimeError("temporal")

        return original(pedido_id)

    tienda._original.consultar_pedido = temporal

    clasificador = ModeloLangGraphRecuperacion([
        AIMessage(
            content="pedido",
            response_metadata={"stop_reason": "end_turn"},
        )
    ])

    especialista = ModeloLangGraphRecuperacion([
        AIMessage(
            content="",
            tool_calls=[{
                "name": "consultar_pedido",
                "args": {"pedido_id": "1234"},
                "id": "call_1",
                "type": "tool_call",
            }],
            response_metadata={"stop_reason": "tool_use"},
        ),
        AIMessage(
            content="",
            tool_calls=[{
                "name": "consultar_pedido",
                "args": {"pedido_id": "1234"},
                "id": "call_2",
                "type": "tool_call",
            }],
            response_metadata={"stop_reason": "tool_use"},
        ),
        AIMessage(
            content="El pedido 1234 figura como enviado.",
            response_metadata={"stop_reason": "end_turn"},
        ),
    ])

    app = construir_grafo(
        CONFIG,
        tienda=tienda,
        modelos=(clasificador, especialista),
    )

    estado = app.invoke(
        {
            "consulta": "Estado del pedido 1234",
            "mensajes": [],
            "rondas_herramientas": 0,
            "respuesta": "",
            "error": None,
        },
        config={"recursion_limit": 20},
    )

    assert estado["error"] is None
    assert estado["respuesta"] == (
        "El pedido 1234 figura como enviado."
    )
    assert len(tienda.registro) == 2
    assert tienda.registro[0]["error"] == "RuntimeError"
    assert tienda.registro[1]["error"] is None
    assert "ERROR_HERRAMIENTA" not in estado["respuesta"]


def test_integracion_langgraph_fallo_persistente():
    tienda = Tienda()

    def persistente(pedido_id):
        raise RuntimeError("persistente")

    tienda._original.consultar_pedido = persistente

    clasificador = ModeloLangGraphRecuperacion([
        AIMessage(
            content="pedido",
            response_metadata={"stop_reason": "end_turn"},
        )
    ])

    especialista = ModeloLangGraphRecuperacion([
        AIMessage(
            content="",
            tool_calls=[{
                "name": "consultar_pedido",
                "args": {"pedido_id": "1234"},
                "id": "call_1",
                "type": "tool_call",
            }],
            response_metadata={"stop_reason": "tool_use"},
        ),
        AIMessage(
            content=(
                "No puedo confirmar el estado del pedido "
                "porque la consulta fallo."
            ),
            response_metadata={"stop_reason": "end_turn"},
        ),
    ])

    app = construir_grafo(
        CONFIG,
        tienda=tienda,
        modelos=(clasificador, especialista),
    )

    estado = app.invoke(
        {
            "consulta": "Estado del pedido 1234",
            "mensajes": [],
            "rondas_herramientas": 0,
            "respuesta": "",
            "error": None,
        },
        config={"recursion_limit": 20},
    )

    assert estado["error"] is None
    assert "No puedo confirmar" in estado["respuesta"]
    assert len(tienda.registro) == 1
    assert tienda.registro[0]["error"] == "RuntimeError"


def test_integracion_crewai_recuperacion_temporal(monkeypatch):
    tienda = Tienda()
    original = tienda._original.consultar_pedido
    intentos = {"n": 0}

    def temporal(pedido_id):
        intentos["n"] += 1

        if intentos["n"] == 1:
            raise RuntimeError("temporal")

        return original(pedido_id)

    tienda._original.consultar_pedido = temporal

    equipo, control, _, modelos = construir_equipo(
        CONFIG,
        tienda=tienda,
    )

    clasificador, especialista = modelos

    def llamada(self, messages, *args, **kwargs):
        if self is clasificador:
            self._ultimo_stop_reason = "end_turn"
            return "pedido"

        self._ultimo_stop_reason = "end_turn"
        primero = tienda.consultar_pedido("1234")
        segundo = tienda.consultar_pedido("1234")

        assert primero.startswith("ERROR_HERRAMIENTA:")
        assert "ERROR_HERRAMIENTA" not in segundo

        return "El pedido 1234 figura como enviado."

    monkeypatch.setattr(
        AnthropicCompletion,
        "call",
        llamada,
    )

    salida = equipo.kickoff(
        inputs={
            "consulta_json": (
                '{"consulta": "Estado del pedido 1234"}'
            )
        }
    )

    assert salida.raw == (
        "El pedido 1234 figura como enviado."
    )
    assert control.ejecutada
    assert control.categoria == "pedido"
    assert len(tienda.registro) == 2
    assert tienda.registro[0]["error"] == "RuntimeError"
    assert tienda.registro[1]["error"] is None
    assert tienda.incidencias == []


def test_integracion_crewai_fallo_persistente(monkeypatch):
    tienda = Tienda()

    def persistente(pedido_id):
        raise RuntimeError("persistente")

    tienda._original.consultar_pedido = persistente

    equipo, control, _, modelos = construir_equipo(
        CONFIG,
        tienda=tienda,
    )

    clasificador, especialista = modelos

    def llamada(self, messages, *args, **kwargs):
        if self is clasificador:
            self._ultimo_stop_reason = "end_turn"
            return "pedido"

        self._ultimo_stop_reason = "end_turn"
        error = tienda.consultar_pedido("1234")
        assert error.startswith("ERROR_HERRAMIENTA:")
        return (
            "No puedo confirmar el estado del pedido "
            "porque la consulta fallo."
        )

    monkeypatch.setattr(
        AnthropicCompletion,
        "call",
        llamada,
    )

    salida = equipo.kickoff(
        inputs={
            "consulta_json": (
                '{"consulta": "Estado del pedido 1234"}'
            )
        }
    )

    assert salida.raw == (
        "No puedo confirmar el estado del pedido "
        "porque la consulta fallo."
    )
    assert control.categoria == "pedido"
    assert len(tienda.registro) == 1
    assert tienda.registro[0]["error"] == "RuntimeError"


def test_sqlite_temp_readonly_quickcheck(tmp_path):
    ruta = tmp_path / "robustez.sqlite"

    conexion = sqlite3.connect(ruta)
    conexion.execute(
        "CREATE TABLE pedido "
        "(pedido_id TEXT PRIMARY KEY, estado TEXT)"
    )
    conexion.execute(
        "INSERT INTO pedido VALUES (?, ?)",
        ("1234", "enviado"),
    )
    conexion.commit()
    conexion.close()

    conexion = sqlite3.connect(
        f"file:{ruta}?mode=ro",
        uri=True,
    )

    try:
        assert conexion.execute(
            "SELECT estado FROM pedido "
            "WHERE pedido_id = '1234'"
        ).fetchone()[0] == "enviado"
        assert conexion.execute(
            "PRAGMA quick_check"
        ).fetchone()[0] == "ok"
    finally:
        conexion.close()
