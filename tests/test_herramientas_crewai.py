"""Pruebas offline de los adaptadores de herramientas CrewAI."""

import pytest

from crewai.tools import BaseTool

from multiagent.herramientas_crewai import (
    crear_herramientas,
)

from multiagent.tienda import Tienda


@pytest.fixture
def entorno():
    tienda = Tienda()

    herramientas = {
        herramienta.name: herramienta
        for herramienta in crear_herramientas(tienda)
    }

    return tienda, herramientas


def test_tres_herramientas(entorno):
    _, herramientas = entorno

    assert set(herramientas) == {
        "consultar_pedido",
        "buscar_faq",
        "abrir_incidencia",
    }

    assert all(
        isinstance(herramienta, BaseTool)
        for herramienta in herramientas.values()
    )


@pytest.mark.parametrize(
    "nombre,campos",
    [
        ("consultar_pedido", {"pedido_id"}),
        ("buscar_faq", {"tema"}),
        (
            "abrir_incidencia",
            {"pedido_id", "motivo"},
        ),
    ],
)
def test_esquemas(entorno, nombre, campos):
    _, herramientas = entorno

    esquema = herramientas[
        nombre
    ].args_schema.model_json_schema()

    assert set(esquema["properties"]) == campos
    assert set(esquema["required"]) == campos

    for campo in campos:
        assert (
            esquema["properties"][campo]["type"]
            == "string"
        )


def test_consultar_pedido(entorno):
    tienda, herramientas = entorno

    resultado = herramientas[
        "consultar_pedido"
    ].run(pedido_id="1234")

    assert "RayoExpress" in resultado
    assert "16/12/2026" in resultado

    assert len(tienda.registro) == 1

    assert (
        tienda.registro[0]["nombre"]
        == "consultar_pedido"
    )


def test_pedido_inexistente(entorno):
    tienda, herramientas = entorno

    resultado = herramientas[
        "consultar_pedido"
    ].run(pedido_id="9999")

    assert "No existe" in resultado
    assert tienda.incidencias == []


@pytest.mark.parametrize(
    "tema,esperado",
    [
        ("envio", "9,95"),
        ("devoluciones", "30"),
        ("garantia", "3"),
        ("descuentos", "PRIMERAGPU"),
    ],
)
def test_faq(entorno, tema, esperado):
    tienda, herramientas = entorno

    resultado = herramientas[
        "buscar_faq"
    ].run(tema=tema)

    assert esperado in resultado
    assert len(tienda.registro) == 1


def test_abrir_incidencia(entorno):
    tienda, herramientas = entorno

    resultado = herramientas[
        "abrir_incidencia"
    ].run(
        pedido_id="1236",
        motivo="Solicitud de devolucion",
    )

    assert "INC-0001" in resultado
    assert "revisión humana" in resultado
    assert len(tienda.incidencias) == 1


def test_proteccion_duplicados(entorno):
    tienda, herramientas = entorno

    herramienta = herramientas["abrir_incidencia"]

    argumentos = {
        "pedido_id": "1236",
        "motivo": "Solicitud de devolucion",
    }

    primera = herramienta.run(**argumentos)
    segunda = herramienta.run(**argumentos)

    assert "INC-0001" in primera

    assert segunda.startswith(
        "INCIDENCIA_EXISTENTE"
    )

    assert len(tienda.incidencias) == 1
    assert len(tienda.registro) == 2


def test_incidencia_pedido_inexistente(entorno):
    tienda, herramientas = entorno

    resultado = herramientas[
        "abrir_incidencia"
    ].run(
        pedido_id="9999",
        motivo="Devolucion",
    )

    assert "ERROR" in resultado
    assert tienda.incidencias == []


def test_validacion_argumentos_negocio(entorno):
    tienda, herramientas = entorno

    resultado = herramientas[
        "consultar_pedido"
    ].run(pedido_id="abc")

    assert "ERROR_VALIDACION" in resultado
    assert len(tienda.registro) == 1


def test_fallo_controlado(entorno, monkeypatch):
    tienda, herramientas = entorno

    def fallo(*args, **kwargs):
        raise RuntimeError("Detalle interno")

    monkeypatch.setattr(
        tienda._original,
        "consultar_pedido",
        fallo,
    )

    resultado = herramientas[
        "consultar_pedido"
    ].run(pedido_id="1234")

    assert "ERROR_HERRAMIENTA" in resultado
    assert "Detalle interno" not in resultado

    assert (
        tienda.registro[0]["error"]
        == "RuntimeError"
    )


def test_cache_desactivada(entorno):
    _, herramientas = entorno

    for herramienta in herramientas.values():
        assert not herramienta.cache_function(
            {},
            "resultado",
        )


def test_aislamiento():
    primera = Tienda()
    segunda = Tienda()

    herramientas_primera = {
        h.name: h
        for h in crear_herramientas(primera)
    }

    herramientas_segunda = {
        h.name: h
        for h in crear_herramientas(segunda)
    }

    herramientas_primera[
        "abrir_incidencia"
    ].run(
        pedido_id="1236",
        motivo="Devolucion",
    )

    assert len(primera.incidencias) == 1
    assert segunda.incidencias == []

    herramientas_segunda[
        "consultar_pedido"
    ].run(pedido_id="1234")

    assert len(primera.registro) == 1
    assert len(segunda.registro) == 1
