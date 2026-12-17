"""Validación determinista de la clasificación del cliente."""

from dataclasses import dataclass
from typing import Literal


Categoria = Literal[
    "pedido",
    "devolucion",
    "duda_general",
]

CATEGORIAS = frozenset({
    "pedido",
    "devolucion",
    "duda_general",
})

FALLBACK: Categoria = "duda_general"


@dataclass(frozen=True)
class Clasificacion:
    categoria: Categoria
    valida: bool
    fallback_aplicado: bool


def validar_categoria(
    respuesta: object,
) -> Clasificacion:
    """Acepta únicamente las tres categorías permitidas."""

    if isinstance(respuesta, str):
        categoria = respuesta.strip().lower()

        if categoria in CATEGORIAS:
            return Clasificacion(
                categoria=categoria,
                valida=True,
                fallback_aplicado=False,
            )

    return Clasificacion(
        categoria=FALLBACK,
        valida=False,
        fallback_aplicado=True,
    )
