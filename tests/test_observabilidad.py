"""Pruebas offline de observabilidad compartida."""

import json
import socket

from dataclasses import replace

import pytest

from langchain_core.messages import AIMessage

from multiagent.observabilidad import (
    Observabilidad,
    crear_observabilidad,
    limpiar_datos,
    limpiar_texto,
)
from multiagent.settings import Settings

import equipo_langgraph
import equipo_crewai


@pytest.fixture(autouse=True)
def bloquear_red(monkeypatch):
    def prohibido(*args, **kwargs):
        raise AssertionError("Conexion externa bloqueada")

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


def test_observabilidad_desactivada_no_inicializa(monkeypatch):
    creada = []

    class ClienteNoPermitido:
        def __init__(self, **kwargs):
            creada.append(kwargs)

    import langfuse

    monkeypatch.setattr(
        langfuse,
        "Langfuse",
        ClienteNoPermitido,
    )

    observabilidad = crear_observabilidad(
        framework="langgraph",
        consulta="Consulta ficticia",
        config=replace(
            Settings(),
            langfuse_enabled=False,
        ),
    )

    assert creada == []
    assert not observabilidad.estado.inicializado
    assert observabilidad.estado.solicitado is False
    assert observabilidad.estado_publico[
        "exportacion_confirmada"
    ] is False


def test_configuracion_incompleta():
    observabilidad = Observabilidad(
        enabled=True,
        public_key=None,
        secret_key=None,
        framework="langgraph",
    )

    assert observabilidad.estado.solicitado
    assert not observabilidad.estado.inicializado
    assert observabilidad.estado.error == (
        "configuracion_incompleta"
    )


class ObservacionSimulada:
    def __init__(self, nombre):
        self.nombre = nombre
        self.actualizaciones = []
        self.terminada = False
        self.cierres = 0

    def start_observation(self, **kwargs):
        hijo = ObservacionSimulada(
            kwargs["name"]
        )
        return hijo

    def update(self, **kwargs):
        self.actualizaciones.append(kwargs)
        return self

    def end(self):
        self.terminada = True
        self.cierres += 1
        return self


class ClienteSimulado:
    def __init__(self, **kwargs):
        self.raiz = ObservacionSimulada("consulta")
        self.flujo = []
        self.trace_id = None

    def start_observation(self, **kwargs):
        return self.raiz

    def get_current_trace_id(self):
        return "offline-trace"

    def flush(self):
        self.flujo.append("flush")

    def shutdown(self):
        self.flujo.append("shutdown")


def test_inicializacion_y_jerarquia_simulada(monkeypatch):
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    cliente = {}

    def fabrica(**kwargs):
        objeto = ClienteSimulado(**kwargs)
        cliente["objeto"] = objeto
        return objeto

    import langfuse

    monkeypatch.setattr(
        langfuse,
        "Langfuse",
        fabrica,
    )

    observabilidad = Observabilidad(
        enabled=True,
        public_key="pk-fictiva",
        secret_key="sk-fictiva",
        host="http://offline.invalid",
        framework="langgraph",
        consulta="Pedido 1234",
    )

    observabilidad.iniciar_operacion(
        "clasificador",
        "clasificador",
        "span",
        metadata={"categoria": "pedido"},
    )
    observabilidad.iniciar_operacion(
        "especialista",
        "especialista",
        "span",
    )
    observabilidad.iniciar_operacion(
        "herramienta",
        "consultar_pedido",
        "tool",
    )
    observabilidad.finalizar(
        "herramienta",
        output={"pedido": "1234"},
    )
    observabilidad.finalizar_consulta(
        salida="Pedido enviado",
        error=None,
        metadata={"categoria": "pedido"},
    )

    assert observabilidad.estado.inicializado
    assert observabilidad.estado.trace_id == (
        "offline-trace"
    )
    assert set(observabilidad._observaciones) == {
        "clasificador",
        "especialista",
    }
    assert "herramienta" in observabilidad._cerradas

    creada = []

    class ClienteNoPermitido:
        def __init__(self, **kwargs):
            creada.append(kwargs)

    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    monkeypatch.setattr(
        langfuse,
        "Langfuse",
        ClienteNoPermitido,
    )

    bloqueada = Observabilidad(
        enabled=True,
        public_key="pk-fictiva",
        secret_key="sk-fictiva",
        framework="langgraph",
    )

    assert creada == []
    assert bloqueada.estado.solicitado
    assert not bloqueada.estado.inicializado
    assert bloqueada.estado.error == "otel_sdk_disabled"
    assert bloqueada.estado_publico[
        "exportacion_confirmada"
    ] is False


def test_cierre_finalizacion_idempotente(monkeypatch):
    cliente = {}

    def fabrica(**kwargs):
        objeto = ClienteSimulado(**kwargs)
        cliente["objeto"] = objeto
        return objeto

    import langfuse

    monkeypatch.setattr(langfuse, "Langfuse", fabrica)
    observabilidad = Observabilidad(
        enabled=True,
        public_key="pk-fictiva",
        secret_key="sk-fictiva",
        framework="langgraph",
    )
    observabilidad.iniciar_operacion(
        "clasificador",
        "clasificador",
        "span",
    )
    observabilidad.finalizar(
        "clasificador",
        output={"validacion": False},
    )
    observabilidad.finalizar(
        "clasificador",
        output={"validacion": False},
    )

    assert "clasificador" not in (
        observabilidad._observaciones
    )


@pytest.mark.parametrize(
    "texto",
    [
        "sk=secreto",
        "Authorization: Bearer secreto",
        "C:\\Users\\persona\\archivo.txt",
        "/home/persona/archivo.txt",
    ],
)
def test_saneamiento(texto):
    limpio = limpiar_texto(texto)

    assert "secreto" not in limpio
    assert "persona" not in limpio
    assert "C:\\Users" not in limpio


def test_saneamiento_recursivo_y_objeto_no_serializable():
    limpio = limpiar_datos({
        "headers": {
            "Authorization": "Bearer sk-ant-ficticio",
            "ruta": "C:\\Users\\persona\\secreto.txt",
        },
        "coleccion": list(range(80)),
        "objeto": object(),
    })

    assert limpio["headers"] == "[oculto]"
    assert isinstance(limpio["headers"], str)
    serializado = json.dumps(limpio, ensure_ascii=False)
    for secreto in (
        "Bearer",
        "sk-ant-ficticio",
        "Authorization",
        "persona",
        "secreto",
        "C:\\Users",
    ):
        assert secreto not in serializado
    assert "persona" not in str(limpio)
    assert "[coleccion_limitada]" in limpio["coleccion"]
    assert limpio["objeto"] == "[objeto_no_serializable]"


def test_fallo_inicializacion_isolado(monkeypatch):
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    import langfuse

    def fallo(**kwargs):
        raise RuntimeError("fallo interno")

    monkeypatch.setattr(
        langfuse,
        "Langfuse",
        fallo,
    )

    observabilidad = Observabilidad(
        enabled=True,
        public_key="pk-fictiva",
        secret_key="sk-fictiva",
        framework="crewai",
    )

    assert not observabilidad.estado.inicializado
    assert observabilidad.estado.error == "RuntimeError"


def test_metricas_sin_doble_contabilizacion():
    observabilidad = Observabilidad(
        enabled=False,
        framework="langgraph",
    )

    observabilidad.iniciar_operacion(
        "generacion",
        "especialista",
        "generation",
        usage_details={
            "input": 100,
            "output": 20,
            "cache_read_input_tokens": 30,
        },
    )

    estado = observabilidad.estado_publico

    assert estado["solicitado"] is False
    assert "generacion" not in (
        observabilidad._observaciones
    )


def test_estado_observabilidad_langgraph():
    config = replace(
        Settings(),
        langfuse_enabled=False,
    )

    observabilidad = Observabilidad(
        enabled=config.langfuse_enabled,
        framework="langgraph",
    )

    assert observabilidad.estado_publico == {
        "solicitado": False,
        "inicializado": False,
        "exportacion_confirmada": False,
        "error": None,
        "trace_id": None,
    }


def test_compatibilidad_sdk_langfuse_offline(monkeypatch):
    monkeypatch.delenv(
        "OTEL_SDK_DISABLED",
        raising=False,
    )
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export import (
        SpanExporter,
        SpanExportResult,
    )
    from opentelemetry.sdk.trace import TracerProvider

    class ExportadorMemoria(SpanExporter):
        def __init__(self):
            self.spans = []

        def export(self, spans):
            self.spans.extend(spans)
            return SpanExportResult.SUCCESS

        def shutdown(self):
            return None

        def get_finished_spans(self):
            return list(self.spans)

    exportador = ExportadorMemoria()
    proveedor = TracerProvider()
    proveedor.add_span_processor(
        SimpleSpanProcessor(exportador)
    )

    cliente = Langfuse(
        public_key="pk-fictiva",
        secret_key="sk-fictiva",
        host="http://offline.invalid",
        tracing_enabled=True,
        tracer_provider=proveedor,
        span_exporter=exportador,
        flush_interval=0.1,
    )

    try:
        raiz = cliente.start_observation(
            name="consulta",
            as_type="chain",
            input={"consulta": "Pedido 1234"},
        )
        hijo = raiz.start_observation(
            name="especialista",
            as_type="generation",
            model="claude-test",
            usage_details={
                "input": 10,
                "output": 3,
            },
        )
        hijo.update(
            output={"respuesta": "Pedido enviado"},
        )
        hijo.end()
        raiz.end()
        cliente.flush()

        spans = exportador.get_finished_spans()

        assert spans
        assert len(spans) >= 2
    finally:
        cliente.shutdown()


def test_secuencia_especialista_herramienta_especialista(
    monkeypatch,
):
    monkeypatch.delenv(
        "OTEL_SDK_DISABLED",
        raising=False,
    )

    import langfuse

    from langchain_core.messages import AIMessage

    from equipo_langgraph import construir_grafo
    from multiagent.settings import Settings
    from multiagent.tienda import Tienda

    registro = []

    class ObservacionRegistrada:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.cierres = 0
            registro.append(self)

        def start_observation(self, **kwargs):
            return ObservacionRegistrada(**kwargs)

        def update(self, **kwargs):
            return self

        def end(self):
            self.cierres += 1
            return self

    class ClienteRegistrado:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start_observation(self, **kwargs):
            return ObservacionRegistrada(**kwargs)

        def get_current_trace_id(self):
            return "offline-trace"

        def flush(self):
            return None

        def shutdown(self):
            return None

    monkeypatch.setattr(
        langfuse,
        "Langfuse",
        ClienteRegistrado,
    )

    observabilidad = Observabilidad(
        enabled=True,
        public_key="pk-fictiva",
        secret_key="sk-fictiva",
        host="http://offline.invalid",
        framework="langgraph",
        consulta="Pedido 1234",
    )

    class ModeloSecuencia:
        def __init__(self, respuestas):
            self.respuestas = list(respuestas)

        def bind_tools(self, herramientas):
            return self

        def invoke(self, mensajes):
            return self.respuestas.pop(0)

    clasificador = ModeloSecuencia([
        AIMessage(
            content="pedido",
            response_metadata={
                "stop_reason": "end_turn",
            },
        ),
    ])
    especialista = ModeloSecuencia([
        AIMessage(
            content="",
            tool_calls=[{
                "name": "consultar_pedido",
                "args": {"pedido_id": "1234"},
                "id": "call-1",
                "type": "tool_call",
            }],
            response_metadata={
                "stop_reason": "tool_use",
            },
        ),
        AIMessage(
            content="Pedido enviado.",
            response_metadata={
                "stop_reason": "end_turn",
            },
        ),
    ])

    app = construir_grafo(
        Settings(),
        tienda=Tienda(),
        modelos=(clasificador, especialista),
        observabilidad=observabilidad,
    )

    resultado = app.invoke(
        {
            "consulta": (
                "Hola, ¿dónde está mi pedido 1234?"
            ),
            "mensajes": [],
            "rondas_herramientas": 0,
            "respuesta": "",
            "error": None,
        },
        config={"recursion_limit": 20},
    )

    assert resultado["error"] is None
    assert resultado["rondas_herramientas"] == 1
    assert observabilidad.estado.inicializado
    assert observabilidad.estado.error is None

    generaciones = [
        item for item in registro
        if item.kwargs.get("as_type") == "generation"
        and item.kwargs.get("name") == "especialista"
    ]
    spans = [
        item for item in registro
        if item.kwargs.get("as_type") == "span"
        and item.kwargs.get("name") == "especialista"
    ]
    herramientas = [
        item for item in registro
        if item.kwargs.get("as_type") == "tool"
    ]

    assert len(generaciones) == 2
    assert len(spans) == 2
    assert len(herramientas) == 1
    assert all(
        item.cierres == 1
        for item in generaciones + spans + herramientas
    )
    assert {
        clave for clave in observabilidad._cerradas
        if clave.startswith("generacion:especialista:")
    } == {
        "generacion:especialista:1",
        "generacion:especialista:2",
    }
    assert {
        clave for clave in observabilidad._cerradas
        if clave.startswith("especialista:")
    } == {"especialista:1", "especialista:2"}
    assert any(
        clave.startswith("herramienta:1:")
        for clave in observabilidad._cerradas
    )


def test_segunda_revision_no_reutiliza_la_traza(
    monkeypatch,
):
    monkeypatch.delenv(
        "OTEL_SDK_DISABLED",
        raising=False,
    )

    import langfuse

    from langchain_core.messages import AIMessage

    from equipo_langgraph import construir_grafo
    from multiagent.settings import Settings
    from multiagent.tienda import Tienda

    class ObservacionRegistrada:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.cierres = 0

        def start_observation(self, **kwargs):
            return ObservacionRegistrada(**kwargs)

        def update(self, **kwargs):
            return self

        def end(self):
            self.cierres += 1
            return self

    class ClienteRegistrado:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start_observation(self, **kwargs):
            return ObservacionRegistrada(**kwargs)

        def get_current_trace_id(self):
            return "offline-trace"

        def flush(self):
            return None

        def shutdown(self):
            return None

    monkeypatch.setattr(
        langfuse,
        "Langfuse",
        ClienteRegistrado,
    )

    class ModeloSecuencia:
        def __init__(self, respuestas):
            self.respuestas = list(respuestas)

        def bind_tools(self, herramientas):
            return self

        def invoke(self, mensajes):
            return self.respuestas.pop(0)

    observabilidad = Observabilidad(
        enabled=True,
        public_key="pk-fictiva",
        secret_key="sk-fictiva",
        host="http://offline.invalid",
        framework="langgraph",
        consulta="Devolucion de prueba",
    )
    texto = AIMessage(
        content="Respuesta revisable.",
        response_metadata={"stop_reason": "end_turn"},
    )
    app = construir_grafo(
        Settings(),
        tienda=Tienda(),
        modelos=(
            ModeloSecuencia([
                AIMessage(
                    content="devolucion",
                    response_metadata={
                        "stop_reason": "end_turn",
                    },
                ),
            ]),
            ModeloSecuencia([texto, texto]),
        ),
        con_revisor=True,
        modelo_revisor=ModeloSecuencia([
            AIMessage(
                content=(
                    '{"aprobada": false, '
                    '"comentarios": "Corrige la respuesta."}'
                ),
                response_metadata={
                    "stop_reason": "end_turn",
                },
            ),
            AIMessage(
                content=(
                    '{"aprobada": true, "comentarios": ""}'
                ),
                response_metadata={
                    "stop_reason": "end_turn",
                },
            ),
        ]),
        observabilidad=observabilidad,
    )

    resultado = app.invoke(
        {
            "consulta": "Quiero devolver un pedido.",
            "mensajes": [],
            "rondas_herramientas": 0,
            "respuesta": "",
            "error": None,
        },
        config={"recursion_limit": 20},
    )

    assert resultado["error"] is None
    assert len(resultado["revisiones"]) == 2
    assert observabilidad.estado.error is None
    assert "revisor" not in observabilidad._cerradas
    assert {
        clave for clave in observabilidad._cerradas
        if clave.startswith("revisor:")
    } == {"revisor:1", "revisor:2"}
