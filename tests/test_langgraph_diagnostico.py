"""Diagnostico offline de las respuestas del revisor."""

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from equipo_langgraph import (
    RESPUESTA_SEGURA,
    crear_modelos,
    crear_revisor,
)

from multiagent.settings import Settings
from multiagent.revision import esquema_revision

from test_langgraph_revisor import (
    APROBACION,
    RECHAZO,
    PROPUESTA,
    CORREGIDA,
    bloquear_red,
    ejecutar,
    llamada,
)


def diagnostico(estado, indice=0):
    return estado["revisiones"][indice]["diagnostico"]


def comprobar_invalidez(salida, motivo):
    estado, _, tienda = ejecutar(
        [PROPUESTA],
        [salida],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] is not None
    assert estado["correcciones_realizadas"] == 0
    assert len(estado["revisiones"]) == 1
    assert not estado["revisiones"][0]["valida"]
    assert diagnostico(estado)["motivo_invalidez"] == motivo
    assert tienda.registro == []
    assert tienda.incidencias == []

    return estado


def test_diagnostico_aprobacion():
    uso = {
        "input_tokens": 500,
        "output_tokens": 12,
        "total_tokens": 512,
    }

    estado, _, _ = ejecutar(
        [PROPUESTA],
        [
            AIMessage(
                content=APROBACION,
                response_metadata={
                    "stop_reason": "end_turn"
                },
                usage_metadata=uso,
            )
        ],
    )

    d = diagnostico(estado)

    assert estado["respuesta"] == PROPUESTA
    assert estado["error"] is None
    assert d["stop_reason"] == "end_turn"
    assert d["uso"] == uso
    assert d["caracteres_texto"] == len(APROBACION)
    assert d["llamadas_herramientas"] == 0
    assert d["llamadas_invalidas"] == 0
    assert d["motivo_invalidez"] is None


def test_diagnostico_limite_razonamiento():
    uso = {
        "input_tokens": 1000,
        "output_tokens": 256,
        "total_tokens": 1256,
        "output_token_details": {
            "reasoning": 256
        },
    }

    estado = comprobar_invalidez(
        AIMessage(
            content=[
                {
                    "type": "thinking",
                    "thinking": "Razonamiento simulado",
                    "signature": "simulada",
                }
            ],
            response_metadata={
                "stop_reason": "max_tokens"
            },
            usage_metadata=uso,
        ),
        "limite_tokens",
    )

    d = diagnostico(estado)

    assert d["stop_reason"] == "max_tokens"
    assert d["caracteres_texto"] == 0
    assert d["uso"]["output_tokens"] == 256

    assert d["uso"]["output_token_details"][
        "reasoning"
    ] == 256

    assert "Razonamiento simulado" not in str(d)


def test_diagnostico_texto_vacio():
    estado = comprobar_invalidez(
        AIMessage(
            content="   ",
            response_metadata={
                "stop_reason": "end_turn"
            },
        ),
        "texto_vacio",
    )

    assert diagnostico(estado)["caracteres_texto"] == 0


@pytest.mark.parametrize(
    "texto, motivo",
    [
        (
            "Esto no es JSON",
            "json_invalido",
        ),
        (
            '{"aprobada": "true", "comentarios": ""}',
            "booleano_invalido",
        ),
    ],
    ids=["json_invalido", "esquema_invalido"],
)
def test_diagnostico_json_invalido(texto, motivo):
    estado = comprobar_invalidez(
        AIMessage(
            content=texto,
            response_metadata={
                "stop_reason": "end_turn"
            },
        ),
        motivo,
    )

    assert diagnostico(estado)[
        "caracteres_texto"
    ] == len(texto)


def test_diagnostico_herramienta():
    estado = comprobar_invalidez(
        llamada(
            "consultar_pedido",
            {"pedido_id": "1234"},
            "call_prohibida",
        ),
        "herramientas_no_permitidas",
    )

    assert diagnostico(estado)[
        "llamadas_herramientas"
    ] == 1


def test_diagnostico_herramienta_invalida():
    estado = comprobar_invalidez(
        AIMessage(
            content="",
            invalid_tool_calls=[
                {
                    "name": "consultar_pedido",
                    "args": "{",
                    "id": "call_invalida",
                    "error": "JSON incorrecto",
                    "type": "invalid_tool_call",
                }
            ],
        ),
        "herramientas_no_permitidas",
    )

    assert diagnostico(estado)[
        "llamadas_invalidas"
    ] == 1


def test_diagnostico_tipo_invalido():
    comprobar_invalidez(
        HumanMessage(content=APROBACION),
        "tipo_respuesta_invalido",
    )


def test_diagnostico_excepcion():
    estado = comprobar_invalidez(
        RuntimeError("Fallo simulado"),
        "excepcion_revisor",
    )

    assert estado["error"] == "revisor:RuntimeError"

    d = diagnostico(estado)

    assert d["stop_reason"] is None
    assert d["uso"] is None
    assert d["caracteres_texto"] == 0


def test_diagnosticos_independientes():
    estado, _, _ = ejecutar(
        [PROPUESTA, CORREGIDA],
        [
            AIMessage(
                content=RECHAZO,
                response_metadata={
                    "stop_reason": "end_turn"
                },
                usage_metadata={
                    "input_tokens": 500,
                    "output_tokens": 25,
                    "total_tokens": 525,
                },
            ),
            AIMessage(
                content=APROBACION,
                response_metadata={
                    "stop_reason": "end_turn"
                },
                usage_metadata={
                    "input_tokens": 600,
                    "output_tokens": 12,
                    "total_tokens": 612,
                },
            ),
        ],
    )

    assert estado["respuesta"] == CORREGIDA
    assert estado["error"] is None
    assert estado["correcciones_realizadas"] == 1

    primero = diagnostico(estado, 0)
    segundo = diagnostico(estado, 1)

    assert primero["uso"]["total_tokens"] == 525
    assert segundo["uso"]["total_tokens"] == 612

    assert primero["caracteres_texto"] == len(RECHAZO)
    assert segundo["caracteres_texto"] == len(APROBACION)

    assert primero["motivo_invalidez"] is None
    assert segundo["motivo_invalidez"] is None

    assert primero is not segundo


def test_payload_revisor_sin_thinking():
    config = Settings(api_key="offline-test-key")

    clasificador, especialista = crear_modelos(config)
    revisor = crear_revisor(config)

    mensajes = [
        SystemMessage(content="Prueba offline."),
        HumanMessage(content="Devuelve JSON."),
    ]

    payload = revisor._get_request_payload(mensajes)

    assert payload["model"] == config.reviewer_model
    assert payload["max_tokens"] == config.max_tokens_reviewer
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["max_tokens"] == 1024
    assert payload["output_config"]["format"] == {
        "type": "json_schema",
        "schema": esquema_revision(),
    }
    assert not payload.get("tools")

    for modelo in (clasificador, especialista):
        otro = modelo._get_request_payload(mensajes)

        assert "thinking" not in otro


def test_json_valido_pero_truncado():
    estado = comprobar_invalidez(
        AIMessage(
            content=APROBACION,
            response_metadata={
                "stop_reason": "max_tokens"
            },
        ),
        "limite_tokens",
    )

    assert diagnostico(estado)[
        "caracteres_texto"
    ] == len(APROBACION)


def test_esquema_revision_exacto():
    assert esquema_revision() == {
        "type": "object",
        "properties": {
            "aprobada": {"type": "boolean"},
            "comentarios": {"type": "string"},
        },
        "required": ["aprobada", "comentarios"],
        "additionalProperties": False,
    }


def test_esquema_revision_independiente():
    primero = esquema_revision()

    primero["properties"]["aprobada"]["type"] = "string"
    primero["required"].clear()

    segundo = esquema_revision()

    assert segundo["properties"]["aprobada"]["type"] == "boolean"
    assert segundo["required"] == ["aprobada", "comentarios"]


def test_salida_estructurada_solo_revisor():
    config = Settings(api_key="offline-test-key")
    clasificador, especialista = crear_modelos(config)

    mensajes = [
        HumanMessage(content="Prueba offline.")
    ]

    for modelo in (clasificador, especialista):
        payload = modelo._get_request_payload(mensajes)

        assert "output_config" not in payload
        assert "thinking" not in payload


def test_presupuestos_modelos():
    config = Settings(api_key="offline-test-key")

    assert config.max_tokens_classifier == 64
    assert config.max_tokens_specialist == 2000
    assert config.max_tokens_reviewer == 1024
    assert config.max_reviews == 1



@pytest.mark.parametrize(
    "texto, motivo",
    [
        (
            '{"aprobada": true, "comentarios": "Correcto."}',
            "aprobacion_con_comentarios",
        ),
        (
            '{"aprobada": false, "comentarios": ""}',
            "rechazo_sin_comentarios",
        ),
        (
            '{"aprobada": false, "comentarios": "   "}',
            "rechazo_sin_comentarios",
        ),
        (
            '{"aprobada": true}',
            "claves_invalidas",
        ),
        (
            '{"aprobada": true, "comentarios": "", "extra": 1}',
            "claves_invalidas",
        ),
        (
            '{"aprobada": true, "aprobada": false, "comentarios": ""}',
            "json_invalido",
        ),
        (
            '{"aprobada": false, "comentarios": "' + "x" * 1001 + '"}',
            "comentarios_demasiado_largos",
        ),
    ],
    ids=[
        "aprobacion_con_comentarios",
        "rechazo_sin_comentarios",
        "rechazo_con_espacios",
        "clave_ausente",
        "clave_adicional",
        "clave_duplicada",
        "comentarios_largos",
    ],
)
def test_contrato_semantico_estricto(texto, motivo):
    estado = comprobar_invalidez(
        AIMessage(
            content=texto,
            response_metadata={
                "stop_reason": "end_turn"
            },
        ),
        motivo,
    )

    assert estado["error"] == "revision_invalida"


@pytest.mark.parametrize(
    "stop_reason",
    [
        None,
        "stop_sequence",
        "tool_use",
        "pause_turn",
        "refusal",
    ],
)
def test_finalizacion_anomala_rechazada(stop_reason):
    metadata = (
        {}
        if stop_reason is None
        else {"stop_reason": stop_reason}
    )

    estado = comprobar_invalidez(
        AIMessage(
            content=APROBACION,
            response_metadata=metadata,
        ),
        "finalizacion_no_valida",
    )

    assert estado["error"] == "revision_invalida"
    assert diagnostico(estado)["stop_reason"] == stop_reason


def test_segunda_revision_semanticamente_invalida():
    estado, modelos, tienda = ejecutar(
        [PROPUESTA, CORREGIDA],
        [
            RECHAZO,
            '{"aprobada": true, "comentarios": "Correcto."}',
        ],
    )

    assert estado["respuesta"] == RESPUESTA_SEGURA
    assert estado["error"] == "revision_invalida"
    assert estado["correcciones_realizadas"] == 1

    assert len(estado["revisiones"]) == 2
    assert estado["revisiones"][0]["valida"]
    assert not estado["revisiones"][1]["valida"]

    assert diagnostico(estado, 0)["motivo_invalidez"] is None

    assert diagnostico(estado, 1)["motivo_invalidez"] == (
        "aprobacion_con_comentarios"
    )

    assert len(modelos["especialista"].invocaciones) == 2
    assert len(modelos["revisor"].invocaciones) == 2
    assert tienda.registro == []
    assert tienda.incidencias == []


def test_prompt_revisor_contrato_reforzado():
    estado, modelos, _ = ejecutar(
        [PROPUESTA],
        [APROBACION],
    )

    assert estado["error"] is None

    mensajes = modelos["revisor"].invocaciones[0]["mensajes"]

    prompt = mensajes[0].content

    assert "CONTRATO OBLIGATORIO" in prompt
    assert "Nunca combines" in prompt
    assert chr(10) in prompt
    assert chr(92) + "n" not in prompt
