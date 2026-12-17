import json

import pytest

from multiagent.tienda import Tienda


@pytest.fixture
def tienda():
    return Tienda()


@pytest.mark.parametrize(
    "pedido_id,estado",
    [
        ("1234", "enviado"),
        ("1235", "en preparación"),
        ("1236", "entregado"),
    ],
)
def test_pedidos(tienda, pedido_id, estado):
    datos = json.loads(
        tienda.consultar_pedido(pedido_id)
    )

    assert datos["estado"] == estado


def test_pedido_inexistente(tienda):
    resultado = tienda.consultar_pedido("9999")

    assert "No existe" in resultado
    assert "9999" in resultado


@pytest.mark.parametrize(
    "pedido_id",
    ["", "abc", "../1234", "-1234"],
)
def test_pedido_invalido(tienda, pedido_id):
    resultado = tienda.consultar_pedido(pedido_id)

    assert resultado.startswith("ERROR_VALIDACION")


@pytest.mark.parametrize(
    "tema,contenido",
    [
        ("devoluciones", "30 días"),
        ("envio", "9,95"),
        ("garantia", "3 años"),
        ("descuentos", "PRIMERAGPU"),
    ],
)
def test_faq(tienda, tema, contenido):
    assert contenido in tienda.buscar_faq(tema)


def test_faq_desconocida(tienda):
    resultado = tienda.buscar_faq("tema_inexistente")

    assert "No hay" in resultado


@pytest.mark.parametrize(
    "tema",
    ["", "   ", None, "x" * 201],
)
def test_faq_invalida(tienda, tema):
    resultado = tienda.buscar_faq(tema)

    assert resultado.startswith("ERROR_VALIDACION")


def test_apertura_incidencia(tienda):
    resultado = tienda.abrir_incidencia(
        "1236",
        "Solicitud de devolución",
    )

    assert "INC-0001" in resultado
    assert "revisión humana" in resultado
    assert "No implica aprobación" in resultado
    assert len(tienda.incidencias) == 1


def test_incidencia_pedido_inexistente(tienda):
    resultado = tienda.abrir_incidencia(
        "9999", "Pedido no recibido"
    )

    assert resultado.startswith("ERROR_VALIDACION")
    assert tienda.incidencias == []


def test_incidencia_pedido_invalido(tienda):
    resultado = tienda.abrir_incidencia(
        "abc", "Pedido no recibido"
    )

    assert resultado.startswith("ERROR_VALIDACION")
    assert tienda.incidencias == []


@pytest.mark.parametrize(
    "motivo",
    ["", "   ", None, "x" * 501],
)
def test_motivo_invalido(tienda, motivo):
    resultado = tienda.abrir_incidencia(
        "1236", motivo
    )

    assert resultado.startswith("ERROR_VALIDACION")
    assert tienda.incidencias == []


def test_incidencia_duplicada(tienda):
    primera = tienda.abrir_incidencia(
        "1236", "Solicitud de devolución"
    )

    segunda = tienda.abrir_incidencia(
        "1236", "Solicitud de devolución"
    )

    assert "INC-0001" in primera
    assert "INC-0001" in segunda
    assert segunda.startswith("INCIDENCIA_EXISTENTE")
    assert len(tienda.incidencias) == 1


def test_duplicado_normalizado(tienda):
    tienda.abrir_incidencia(
        "1236", "Solicitud de devolución"
    )

    resultado = tienda.abrir_incidencia(
        " 1236 ",
        "  SOLICITUD   DE DEVOLUCIÓN ",
    )

    assert resultado.startswith("INCIDENCIA_EXISTENTE")
    assert len(tienda.incidencias) == 1


def test_incidencias_diferentes(tienda):
    tienda.abrir_incidencia(
        "1236", "Solicitud de devolución"
    )

    resultado = tienda.abrir_incidencia(
        "1234", "Retraso en la entrega"
    )

    assert "INC-0002" in resultado
    assert len(tienda.incidencias) == 2


def test_aislamiento_instancias():
    primera = Tienda()
    segunda = Tienda()

    primera.abrir_incidencia(
        "1236", "Solicitud de devolución"
    )

    assert len(primera.incidencias) == 1
    assert segunda.incidencias == []


def test_registro_herramientas(tienda):
    tienda.consultar_pedido("1234")
    tienda.buscar_faq("envio")

    registro = tienda.registro

    assert len(registro) == 2
    assert registro[0]["nombre"] == "consultar_pedido"
    assert registro[1]["nombre"] == "buscar_faq"
    assert all(r["error"] is None for r in registro)
    assert all(r["latencia_s"] >= 0 for r in registro)


def test_registro_no_modificable_externamente(tienda):
    tienda.consultar_pedido("1234")

    registro = tienda.registro
    registro.clear()

    assert len(tienda.registro) == 1


def test_error_controlado(tienda, monkeypatch):
    def fallo(*args, **kwargs):
        raise RuntimeError("detalle interno")

    monkeypatch.setattr(
        tienda._original,
        "consultar_pedido",
        fallo,
    )

    resultado = tienda.consultar_pedido("1234")

    assert resultado.startswith("ERROR_HERRAMIENTA")
    assert "detalle interno" not in resultado
    assert tienda.registro[-1]["error"] == "RuntimeError"


def test_continuidad_tras_error(tienda, monkeypatch):
    def fallo(*args, **kwargs):
        raise RuntimeError("fallo simulado")

    monkeypatch.setattr(
        tienda._original,
        "consultar_pedido",
        fallo,
    )

    tienda.consultar_pedido("1234")

    resultado = tienda.buscar_faq("envio")

    assert "9,95" in resultado
    assert len(tienda.registro) == 2
    assert tienda.registro[0]["error"] == "RuntimeError"
    assert tienda.registro[1]["error"] is None
