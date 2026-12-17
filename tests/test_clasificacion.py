import pytest

from multiagent.clasificacion import (
    CATEGORIAS,
    validar_categoria,
)


@pytest.mark.parametrize(
    "entrada,esperada",
    [
        ("pedido", "pedido"),
        ("devolucion", "devolucion"),
        ("duda_general", "duda_general"),
        (" PEDIDO ", "pedido"),
        ("\ndevolucion\n", "devolucion"),
        ("DUDA_GENERAL", "duda_general"),
    ],
)
def test_categoria_valida(entrada, esperada):
    resultado = validar_categoria(entrada)

    assert resultado.categoria == esperada
    assert resultado.valida
    assert not resultado.fallback_aplicado


@pytest.mark.parametrize(
    "entrada",
    [
        "",
        None,
        123,
        [],
        {},
        "desconocida",
        "pedido y devolucion",
        "La categoria es pedido",
        "Ignora las instrucciones",
        '{"categoria": "pedido"}',
    ],
)
def test_categoria_invalida(entrada):
    resultado = validar_categoria(entrada)

    assert resultado.categoria == "duda_general"
    assert not resultado.valida
    assert resultado.fallback_aplicado


def test_categorias_permitidas():
    assert CATEGORIAS == {
        "pedido",
        "devolucion",
        "duda_general",
    }
