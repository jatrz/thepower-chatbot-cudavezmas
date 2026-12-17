"""Clasificacion segura de errores de proveedor."""

import anthropic


def clasificar_error_proveedor(exc: BaseException) -> str:
    """Clasifica un error sin exponer detalles internos."""

    if isinstance(exc, anthropic.APITimeoutError):
        return "timeout"

    if isinstance(exc, anthropic.APIConnectionError):
        return "conexion"

    if isinstance(
        exc,
        (
            anthropic.AuthenticationError,
            anthropic.PermissionDeniedError,
        ),
    ):
        return "configuracion"

    if isinstance(
        exc,
        (
            anthropic.BadRequestError,
            anthropic.UnprocessableEntityError,
        ),
    ):
        return "permanente"

    nombre = type(exc).__name__.lower()
    status_code = getattr(exc, "status_code", None)

    if isinstance(status_code, int):
        if status_code in (408, 409, 429) or status_code >= 500:
            return "transitorio"

        if status_code in (400, 401, 403, 404, 422):
            return "permanente"

    if "timeout" in nombre:
        return "timeout"

    if "connection" in nombre or "connect" in nombre:
        return "conexion"

    if "authentication" in nombre or "permission" in nombre:
        return "configuracion"

    if "badrequest" in nombre or "unprocessable" in nombre:
        return "permanente"

    return "desconocido"
