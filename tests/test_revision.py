"""Pruebas offline del contrato compartido de revision."""

import json

import pytest

from multiagent.revision import (
    COMENTARIOS_INVALIDOS,
    MAX_COMENTARIOS,
    Revision,
    decidir_revision,
    revision_invalida,
    validar_revision,
)


def test_aprobacion_valida():
    resultado = validar_revision(
        '{"aprobada": true, "comentarios": ""}'
    )

    assert resultado == Revision(True, "", True)


def test_rechazo_valido():
    resultado = validar_revision(
        '{"aprobada": false, '
        '"comentarios": "Comprueba la fecha."}'
    )

    assert resultado == Revision(
        False,
        "Comprueba la fecha.",
        True,
    )


def test_espacios_exteriores():
    resultado = validar_revision(
        ' \n {"aprobada": true, "comentarios": ""} \n '
    )

    assert resultado.aprobada is True
    assert resultado.valida is True


def test_normalizacion_comentarios():
    resultado = validar_revision(
        '{"aprobada": false, '
        '"comentarios": "  Corrige el precio.  "}'
    )

    assert resultado.comentarios == "Corrige el precio."
    assert resultado.valida is True


@pytest.mark.parametrize(
    "respuesta",
    [
        None,
        123,
        True,
        {},
        [],
        "",
        "texto libre",
        "null",
        "[]",
        "{}",
        '{"aprobada": true}',
        '{"comentarios": ""}',
        '{"aprobada": "true", "comentarios": ""}',
        '{"aprobada": 1, "comentarios": ""}',
        '{"aprobada": null, "comentarios": ""}',
        '{"aprobada": true, "comentarios": null}',
        '{"aprobada": true, "comentarios": []}',
        '{"aprobada": false, "comentarios": ""}',
        '{"aprobada": false, "comentarios": "   "}',
        '{"aprobada": true, "comentarios": "Error"}',
        '{"aprobada": true, "comentarios": "", "extra": 1}',
        '{"aprobada": false, "aprobada": true, "comentarios": ""}',
        '{"aprobada": true, "comentarios": "", "comentarios": ""}',
        '```json\n{"aprobada": true, "comentarios": ""}\n```',
        '{"aprobada": true, "comentarios": ""} texto',
    ],
)
def test_respuesta_invalida(respuesta):
    resultado = validar_revision(respuesta)

    assert resultado.valida is False
    assert resultado.aprobada is False
    assert resultado.comentarios == COMENTARIOS_INVALIDOS


def test_comentarios_demasiado_largos():
    respuesta = json.dumps({
        "aprobada": False,
        "comentarios": "x" * (MAX_COMENTARIOS + 1),
    })

    assert validar_revision(respuesta).valida is False


def test_longitud_maxima_comentarios():
    respuesta = json.dumps({
        "aprobada": False,
        "comentarios": "x" * MAX_COMENTARIOS,
    })

    assert validar_revision(respuesta).valida is True


@pytest.mark.parametrize(
    "revision, realizadas, maximo, esperada",
    [
        (Revision(True, "", True), 0, 1, "entregar"),
        (Revision(True, "", True), 1, 1, "entregar"),
        (Revision(False, "Error", True), 0, 1, "corregir"),
        (Revision(False, "Error", True), 1, 1, "salida_segura"),
        (Revision(False, "Error", True), 0, 0, "salida_segura"),
        (Revision(True, "", True), 0, 0, "entregar"),
        (revision_invalida(), 0, 1, "salida_segura"),
        (revision_invalida(), 1, 1, "salida_segura"),
        (Revision(True, "", True), 2, 1, "salida_segura"),
    ],
)
def test_decision_revision(
    revision,
    realizadas,
    maximo,
    esperada,
):
    assert decidir_revision(
        revision,
        realizadas,
        maximo,
    ) == esperada


@pytest.mark.parametrize(
    "realizadas, maximo",
    [
        (-1, 1),
        (0, -1),
        (True, 1),
        (0, False),
        (0.5, 1),
        (0, "1"),
    ],
)
def test_limites_invalidos(realizadas, maximo):
    with pytest.raises(ValueError):
        decidir_revision(
            Revision(True, "", True),
            realizadas,
            maximo,
        )


def test_ciclo_acotado():
    rechazo = Revision(
        False,
        "Corrige los datos.",
        True,
    )

    correcciones = 0

    assert decidir_revision(
        rechazo, correcciones, 1
    ) == "corregir"

    correcciones += 1

    assert decidir_revision(
        rechazo, correcciones, 1
    ) == "salida_segura"
