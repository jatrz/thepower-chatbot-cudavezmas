"""Respuestas seguras deterministas basadas en operaciones registradas."""

import re


RESPUESTA_SEGURA = (
    "Lo siento, no he podido completar tu consulta "
    "con garantías. Es necesario que una persona "
    "del equipo revise tu caso."
)


def respuesta_segura_con_incidencias(
    incidencias: object,
) -> str:
    """Conserva operaciones registradas sin ejecutar nuevas acciones."""

    if not isinstance(incidencias, list):
        return RESPUESTA_SEGURA

    confirmadas = []
    vistas = set()

    for incidencia in incidencias:

        if not isinstance(incidencia, dict):
            continue

        numero = incidencia.get("numero")
        pedido_id = incidencia.get("pedido_id")

        if not isinstance(numero, str):
            continue

        if not isinstance(pedido_id, str):
            continue

        if not re.fullmatch(r"INC-[0-9]{4,20}", numero):
            continue

        if not re.fullmatch(r"[0-9]{1,20}", pedido_id):
            continue

        clave = (numero, pedido_id)

        if clave in vistas:
            continue

        vistas.add(clave)

        confirmadas.append(
            f"Consta registrada la incidencia {numero} "
            f"para el pedido {pedido_id}."
        )

    if not confirmadas:
        return RESPUESTA_SEGURA

    return (
        RESPUESTA_SEGURA
        + "\n\n"
        + "\n".join(confirmadas)
        + "\nLas incidencias están pendientes de revisión humana. "
        + "Su apertura no implica la aprobación de una devolución."
    )
