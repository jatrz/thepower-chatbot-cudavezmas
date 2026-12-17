import json

import pytest

from multiagent.clasificacion import CATEGORIAS

from multiagent.prompts import (
    CLASIFICADOR_PROMPT,
    ESPECIALISTA_PROMPT,
    REVISOR_PROMPT,
    entrada_clasificador,
    entrada_especialista,
    entrada_revisor,
)


@pytest.mark.parametrize(
    "categoria",
    sorted(CATEGORIAS),
)
def test_categorias_en_prompt(categoria):
    assert categoria in CLASIFICADOR_PROMPT


def test_clasificador_no_responde_cliente():
    assert "ni respondas al cliente" in CLASIFICADOR_PROMPT


def test_especialista_no_inventa():
    assert "Nunca inventes" in ESPECIALISTA_PROMPT


def test_especialista_no_estima_precios():
    assert "no lo estimes" in ESPECIALISTA_PROMPT


def test_especialista_revision_humana():
    assert "revisión humana" in ESPECIALISTA_PROMPT
    assert "aprobar la devolución" in ESPECIALISTA_PROMPT


def test_especialista_no_duplica_acciones():
    assert "No repitas acciones" in ESPECIALISTA_PROMPT


def test_especialista_gestiona_errores():
    assert "Si una herramienta falla" in ESPECIALISTA_PROMPT


def test_revisor_sin_herramientas():
    assert "No ejecutes herramientas" in REVISOR_PROMPT


def test_entrada_clasificador():
    consulta = '¿Dónde está mi pedido? "Gracias".'

    datos = json.loads(
        entrada_clasificador(consulta)
    )

    assert datos == {"consulta": consulta}


@pytest.mark.parametrize(
    "categoria",
    sorted(CATEGORIAS),
)
def test_entrada_especialista(categoria):
    datos = json.loads(
        entrada_especialista(
            "Consulta de prueba",
            categoria,
        )
    )

    assert datos["consulta"] == "Consulta de prueba"
    assert datos["categoria"] == categoria
    assert datos["comentarios_revision"] == ""
    assert datos["operaciones_previas"] == []


def test_especialista_categoria_invalida():
    with pytest.raises(ValueError):
        entrada_especialista(
            "Consulta",
            "categoria_invalida",
        )


def test_contexto_revision_especialista():
    evidencias = [
        {
            "nombre": "abrir_incidencia",
            "resultado": "INC-0001",
        }
    ]

    datos = json.loads(
        entrada_especialista(
            "Consulta",
            "devolucion",
            "Revisa las condiciones.",
            evidencias,
        )
    )

    assert datos["comentarios_revision"] == (
        "Revisa las condiciones."
    )

    assert datos["operaciones_previas"] == evidencias


def test_entrada_revisor():
    evidencias = [
        {
            "nombre": "consultar_pedido",
            "resultado": "enviado",
        }
    ]

    datos = json.loads(
        entrada_revisor(
            "Consulta",
            "pedido",
            "Tu pedido está enviado.",
            evidencias,
        )
    )

    assert datos["consulta"] == "Consulta"
    assert datos["categoria"] == "pedido"
    assert datos["respuesta_propuesta"] == (
        "Tu pedido está enviado."
    )

    assert datos["evidencias_herramientas"] == evidencias


def test_revisor_categoria_invalida():
    with pytest.raises(ValueError):
        entrada_revisor(
            "Consulta",
            "categoria_invalida",
            "Respuesta",
            [],
        )


@pytest.mark.parametrize(
    "prompt",
    [
        CLASIFICADOR_PROMPT,
        ESPECIALISTA_PROMPT,
        REVISOR_PROMPT,
    ],
)
def test_sin_identificadores_experimentales(prompt):
    for identificador in (
        "1234", "1235", "1236", "9999"
    ):
        assert identificador not in prompt
