"""Validacion y control compartido del agente revisor."""

import json

from dataclasses import dataclass
from typing import Literal


MAX_COMENTARIOS = 1000

COMENTARIOS_INVALIDOS = (
    "No se ha podido validar la decision del revisor."
)

AccionRevision = Literal[
    "entregar",
    "corregir",
    "salida_segura",
]


@dataclass(frozen=True)
class Revision:
    aprobada: bool
    comentarios: str
    valida: bool


def revision_invalida() -> Revision:
    """Devuelve una decision segura ante una salida invalida."""

    return Revision(
        aprobada=False,
        comentarios=COMENTARIOS_INVALIDOS,
        valida=False,
    )


def objeto_sin_duplicados(pares):
    """Impide aceptar claves JSON duplicadas."""

    resultado = {}

    for clave, valor in pares:
        if clave in resultado:
            raise ValueError("Clave JSON duplicada.")

        resultado[clave] = valor

    return resultado


def validar_revision(respuesta: object) -> Revision:
    """Valida estrictamente el contrato JSON del revisor."""

    if not isinstance(respuesta, str):
        return revision_invalida()

    try:
        datos = json.loads(
            respuesta,
            object_pairs_hook=objeto_sin_duplicados,
        )

    except (ValueError, RecursionError):
        return revision_invalida()

    if not isinstance(datos, dict):
        return revision_invalida()

    if set(datos) != {"aprobada", "comentarios"}:
        return revision_invalida()

    aprobada = datos["aprobada"]
    comentarios = datos["comentarios"]

    if type(aprobada) is not bool:
        return revision_invalida()

    if not isinstance(comentarios, str):
        return revision_invalida()

    comentarios = comentarios.strip()

    if len(comentarios) > MAX_COMENTARIOS:
        return revision_invalida()

    if aprobada and comentarios:
        return revision_invalida()

    if not aprobada and not comentarios:
        return revision_invalida()

    return Revision(
        aprobada=aprobada,
        comentarios=comentarios,
        valida=True,
    )


def decidir_revision(
    revision: Revision,
    correcciones_realizadas: int,
    max_correcciones: int,
) -> AccionRevision:
    """Determina la transicion sin superar el limite."""

    for valor in (
        correcciones_realizadas,
        max_correcciones,
    ):
        if type(valor) is not int or valor < 0:
            raise ValueError(
                "Los limites deben ser enteros no negativos."
            )

    if correcciones_realizadas > max_correcciones:
        return "salida_segura"

    if not revision.valida:
        return "salida_segura"

    if revision.aprobada:
        return "entregar"

    if correcciones_realizadas < max_correcciones:
        return "corregir"

    return "salida_segura"


def esquema_revision() -> dict:
    """Esquema JSON de la decision del revisor."""
    return {
        "type": "object",
        "properties": {
            "aprobada": {
                "type": "boolean",
            },
            "comentarios": {
                "type": "string",
            },
        },
        "required": [
            "aprobada",
            "comentarios",
        ],
        "additionalProperties": False,
    }
