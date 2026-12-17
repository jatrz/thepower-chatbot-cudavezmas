"""Observabilidad compartida y opcional con Langfuse 5.3."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping
from decimal import Decimal

from dataclasses import dataclass
from typing import Any


MAX_TEXT = 1000
MAX_METADATA = 200


def limpiar_texto(valor: Any) -> str:
    """Convierte y limita datos destinados a observabilidad."""

    if valor is None:
        return ""

    if isinstance(valor, str):
        texto = valor
    elif isinstance(valor, (int, float, bool)):
        texto = str(valor)
    else:
        texto = type(valor).__name__

    if re.search(
        r"(?i)(authorization|bearer|secret|api[_-]?key|\bsk\s*=)",
        texto,
    ):
        return "[credencial_oculta]"

    texto = re.sub(
        r"(?i)\b(api[_-]?key|secret|authorization|bearer|sk)\b\s*[:=]?\s*\S*",
        "[credencial_oculta]",
        texto,
    )
    texto = re.sub(
        r"(?i)\b(authorization|bearer)\b[^\n]*",
        "[credencial_oculta]",
        texto,
    )
    texto = re.sub(
        r"[A-Za-z]:[\\/][^\s]+",
        "[ruta_oculta]",
        texto,
    )
    texto = re.sub(
        r"/(?:home|mnt)/[^\s]+",
        "[ruta_oculta]",
        texto,
    )

    return texto[:MAX_TEXT]


def limpiar_metadata(datos: Any) -> dict[str, Any]:
    """Devuelve metadatos simples y sin credenciales."""

    if not isinstance(datos, dict):
        return {}

    limpio = {}

    for clave, valor in datos.items():
        nombre = limpiar_texto(clave)

        if not nombre:
            continue

        nombre_bajo = nombre.casefold()

        if any(
            termino in nombre_bajo
            for termino in (
                "api_key",
                "secret",
                "authorization",
                "credential",
                "password",
            )
        ):
            limpio[nombre[:MAX_METADATA]] = "[oculto]"
        elif isinstance(valor, (str, int, float, bool)):
            limpio[nombre[:MAX_METADATA]] = (
                limpiar_texto(valor)
            )
        elif valor is None:
            limpio[nombre[:MAX_METADATA]] = None

    return limpio


def limpiar_datos(
    datos: Any,
    *,
    profundidad: int = 0,
    limite: int = 50,
) -> Any:
    """Sanitiza recursivamente datos antes de enviarlos al SDK."""

    if profundidad >= 5:
        return "[limite_profundidad]"
    if datos is None or isinstance(datos, (bool, int, float)):
        return datos
    if isinstance(datos, str):
        return limpiar_texto(datos)
    if isinstance(datos, Mapping):
        limpio = {}
        for indice, (clave, valor) in enumerate(datos.items()):
            if indice >= limite:
                limpio["[limite]"] = True
                break
            clave_texto = limpiar_texto(str(clave))
            clave_bajo = clave_texto.casefold()
            if any(
                termino in clave_bajo
                for termino in (
                    "api_key", "apikey", "secret", "authorization",
                    "password", "passwd", "token", "credential",
                )
            ) or re.search(
                r"(?i)\b(sk|pk|lk)-(anthropic|ant|proj|live|test)-",
                str(valor),
            ):
                limpio[clave_texto[:MAX_METADATA]] = "[oculto]"
            else:
                limpio[clave_texto[:MAX_METADATA]] = limpiar_datos(
                    valor,
                    profundidad=profundidad + 1,
                    limite=limite,
                )
        return limpio
    if isinstance(datos, (list, tuple, set)):
        elementos = list(datos)[:limite]
        limpio_lista = [
            limpiar_datos(
                valor,
                profundidad=profundidad + 1,
                limite=limite,
            )
            for valor in elementos
        ]
        if len(datos) > limite:
            limpio_lista.append("[coleccion_limitada]")
        return limpio_lista
    return "[objeto_no_serializable]"


@dataclass
class EstadoObservabilidad:
    """Estado verificable sin serializarse en la aplicacion."""

    solicitado: bool
    inicializado: bool = False
    exportacion_confirmada: bool = False
    error: str | None = None
    trace_id: str | None = None


class Observabilidad:
    """Sesion aislada por consulta."""

    def __init__(
        self,
        *,
        enabled: bool,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
        framework: str,
        consulta: str = "",
    ):
        self.estado = EstadoObservabilidad(
            solicitado=enabled,
        )
        self._cliente = None
        self._raiz = None
        self._observaciones = {}
        self._cerradas = set()

        if not enabled:
            return

        if not public_key or not secret_key:
            self.estado.error = "configuracion_incompleta"
            return

        if os.environ.get(
            "OTEL_SDK_DISABLED",
            "",
        ).strip().lower() in {"1", "true", "yes"}:
            self.estado.error = "otel_sdk_disabled"
            return

        try:
            import langfuse

            cliente_kwargs = {
                "public_key": public_key,
                "secret_key": secret_key,
                "tracing_enabled": True,
            }

            if host:
                cliente_kwargs["host"] = host

            self._cliente = langfuse.Langfuse(
                **cliente_kwargs
            )

            self.estado.inicializado = True
            self._raiz = self._cliente.start_observation(
                name="consulta",
                as_type="chain",
                input=limpiar_datos({
                    "framework": framework,
                    "consulta": limpiar_texto(consulta),
                }),
                metadata=limpiar_datos({
                    "framework": framework,
                }),
            )

            try:
                self.estado.trace_id = getattr(
                    self._raiz,
                    "trace_id",
                    None,
                ) or self._cliente.get_current_trace_id()
            except Exception:
                self.estado.trace_id = None

        except Exception as exc:
            self.estado.inicializado = False
            self.estado.error = (
                type(exc).__name__
            )
            self._cliente = None

    @property
    def estado_publico(self) -> dict[str, Any]:
        return {
            "solicitado": self.estado.solicitado,
            "inicializado": self.estado.inicializado,
            "exportacion_confirmada": (
                self.estado.exportacion_confirmada
            ),
            "error": self.estado.error,
            "trace_id": self.estado.trace_id,
        }

    def _crear(
        self,
        clave: str,
        nombre: str,
        tipo: str = "span",
        **datos,
    ):
        if not self._cliente or not self._raiz:
            return None
        if clave in self._observaciones or clave in self._cerradas:
            self.estado.error = (
                self.estado.error or "observacion_duplicada"
            )
            return None

        try:
            argumentos = {
                "name": nombre,
                "as_type": tipo,
            }
            if datos.get("input") is not None:
                argumentos["input"] = limpiar_datos(
                    datos["input"]
                )
            if datos.get("output") is not None:
                argumentos["output"] = limpiar_datos(
                    datos["output"]
                )
            if datos.get("metadata") is not None:
                argumentos["metadata"] = limpiar_datos(
                    datos["metadata"]
                )
            if tipo == "generation":
                if datos.get("model"):
                    argumentos["model"] = limpiar_texto(
                        datos["model"]
                    )
                if datos.get("model_parameters"):
                    argumentos["model_parameters"] = limpiar_datos(
                        datos["model_parameters"]
                    )
                if datos.get("usage_details"):
                    argumentos["usage_details"] = limpiar_datos(
                        datos["usage_details"]
                    )
                if datos.get("cost_details"):
                    argumentos["cost_details"] = limpiar_datos(
                        datos["cost_details"]
                    )
            observacion = self._raiz.start_observation(
                **argumentos
            )
            self._observaciones[clave] = observacion
            return observacion
        except Exception as exc:
            if not self.estado.error:
                self.estado.error = type(exc).__name__
            return None

    def iniciar_operacion(
        self,
        clave: str,
        nombre: str,
        tipo: str = "span",
        **datos,
    ):
        return self._crear(
            clave,
            nombre,
            tipo,
            **datos,
        )

    def actualizar(
        self,
        clave: str,
        **datos,
    ):
        observacion = self._observaciones.get(clave)

        if observacion is None:
            return

        try:
            argumentos = {}
            if datos.get("input") is not None:
                argumentos["input"] = limpiar_datos(
                    datos["input"]
                )
            if datos.get("output") is not None:
                argumentos["output"] = limpiar_datos(
                    datos["output"]
                )
            if datos.get("metadata") is not None:
                argumentos["metadata"] = limpiar_datos(
                    datos["metadata"]
                )
            if datos.get("level") is not None:
                argumentos["level"] = datos["level"]
            if datos.get("status_message") is not None:
                argumentos["status_message"] = limpiar_texto(
                    datos["status_message"]
                )
            if datos.get("model") is not None:
                argumentos["model"] = limpiar_texto(
                    datos["model"]
                )
            if datos.get("model_parameters") is not None:
                argumentos["model_parameters"] = limpiar_datos(
                    datos["model_parameters"]
                )
            if datos.get("usage_details") is not None:
                argumentos["usage_details"] = limpiar_datos(
                    datos["usage_details"]
                )
            if datos.get("cost_details") is not None:
                argumentos["cost_details"] = limpiar_datos(
                    datos["cost_details"]
                )
            observacion.update(**argumentos)
        except Exception as exc:
            if not self.estado.error:
                self.estado.error = type(exc).__name__

    def finalizar(
        self,
        clave: str,
        **datos,
    ):
        observacion = self._observaciones.get(clave)

        if observacion is None:
            return

        self.actualizar(clave, **datos)

        try:
            observacion.end()
            self._cerradas.add(clave)
            self._observaciones.pop(clave, None)
        except Exception as exc:
            if not self.estado.error:
                self.estado.error = type(exc).__name__

    def registrar_error(
        self,
        clave: str,
        tipo_error: str,
    ):
        self.actualizar(
            clave,
            level="ERROR",
            status_message=limpiar_texto(tipo_error),
        )

    def finalizar_consulta(
        self,
        *,
        salida: str,
        error: str | None,
        metadata: dict[str, Any] | None = None,
    ):
        if self._raiz is not None and "consulta" not in self._cerradas:
            try:
                self._raiz.update(
                    output=limpiar_datos({
                        "respuesta": limpiar_texto(salida),
                    }),
                    metadata=limpiar_datos(metadata),
                    level="ERROR" if error else "DEFAULT",
                    status_message=(
                        limpiar_texto(error)
                        if error
                        else None
                    ),
                )
                self._raiz.end()
                self._cerradas.add("consulta")
            except Exception as exc:
                if not self.estado.error:
                    self.estado.error = type(exc).__name__

    def flush(self):
        if not self._cliente:
            return False

        try:
            self._cliente.flush()
            return True
        except Exception as exc:
            if not self.estado.error:
                self.estado.error = type(exc).__name__
            return False

    def cerrar(self):
        if not self._cliente:
            return

        try:
            self._cliente.shutdown()
        except Exception as exc:
            if not self.estado.error:
                self.estado.error = type(exc).__name__


def crear_observabilidad(
    *,
    framework: str,
    consulta: str,
    config: Any,
) -> Observabilidad:
    """Inicializacion diferida controlada por configuracion."""

    enabled = (
        getattr(config, "langfuse_enabled", False)
        is True
    )

    return Observabilidad(
        enabled=enabled,
        public_key=(
            os.environ.get(
                "LANGFUSE_PUBLIC_KEY"
            )
            if enabled
            else None
        ),
        secret_key=(
            os.environ.get(
                "LANGFUSE_SECRET_KEY"
            )
            if enabled
            else None
        ),
        host=(
            os.environ.get(
                "LANGFUSE_HOST"
            )
            if enabled
            else None
        ),
        framework=framework,
        consulta=consulta,
    )
