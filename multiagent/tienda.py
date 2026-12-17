"""Herramientas compartidas y protegidas de CUDA Vez Más."""

import importlib.util
import os
import re
import time
import unicodedata

from copy import deepcopy
from pathlib import Path
from threading import RLock


ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_DEFAULT = (
    ROOT / "referencias" / "s14" / "agente_cuda.py"
)


def cargar_original(ruta=None):
    """Carga una instancia aislada del módulo docente."""

    archivo = Path(
        ruta
        or os.environ.get(
            "CUDA_ORIGINAL_FILE",
            str(ORIGINAL_DEFAULT),
        )
    ).expanduser()

    if not archivo.is_file():
        raise FileNotFoundError(
            "No se encuentra agente_cuda.py. "
            "Configura CUDA_ORIGINAL_FILE."
        )

    spec = importlib.util.spec_from_file_location(
        "cuda_tienda_docente",
        archivo,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "No se puede cargar el módulo docente."
        )

    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)

    return modulo


def normalizar(texto):
    """Normaliza texto para validación y deduplicación."""

    texto = unicodedata.normalize(
        "NFKC", texto
    ).casefold()

    return " ".join(texto.split())


class Tienda:
    """Instancia aislada de las herramientas de negocio."""

    def __init__(self, original=None, observabilidad=None):
        self._original = (
            original
            if original is not None
            else cargar_original()
        )

        self._lock = RLock()
        self._registro = []
        self._incidencias_por_clave = {}
        self._observabilidad = observabilidad

    @property
    def registro(self):
        with self._lock:
            return deepcopy(self._registro)

    @property
    def incidencias(self):
        with self._lock:
            return deepcopy(
                self._original.INCIDENCIAS
            )

    def _ejecutar(
        self, nombre, argumentos, funcion
    ):
        inicio = time.perf_counter()
        error = None
        clave = f"herramienta:{len(self._registro) + 1}"
        if self._observabilidad is not None:
            self._observabilidad.iniciar_operacion(
                clave,
                nombre,
                "tool",
                input=argumentos,
                metadata={
                    "ejecucion": "activa",
                },
            )

        with self._lock:
            try:
                resultado = funcion()

            except Exception as exc:
                error = type(exc).__name__

                resultado = (
                    "ERROR_HERRAMIENTA: No se ha podido "
                    "completar la operación. No confirmes "
                    "su éxito ni inventes resultados."
                )

            self._registro.append({
                "nombre": nombre,
                "argumentos": deepcopy(argumentos),
                "resultado": resultado,
                "error": error,
                "latencia_s": round(
                    time.perf_counter() - inicio,
                    6,
                ),
            })
            if self._observabilidad is not None:
                self._observabilidad.finalizar(
                    clave,
                    output={
                        "resultado": resultado,
                    },
                    metadata={
                        "ejecucion": "completada",
                        "error": error,
                        "latencia_s": round(
                            time.perf_counter() - inicio,
                            6,
                        ),
                    },
                    level="ERROR" if error else "DEFAULT",
                )

        return resultado

    def consultar_pedido(
        self, pedido_id: str
    ) -> str:
        """Consulta estado, producto y entrega de un pedido."""

        def operacion():
            if not isinstance(pedido_id, str):
                return (
                    "ERROR_VALIDACION: "
                    "Identificador de pedido inválido."
                )

            identificador = str(pedido_id).strip()

            if not re.fullmatch(
                r"[0-9]{1,20}", identificador
            ):
                return (
                    "ERROR_VALIDACION: "
                    "Identificador de pedido inválido."
                )

            return self._original.consultar_pedido(
                identificador
            )

        return self._ejecutar(
            "consultar_pedido",
            {"pedido_id": pedido_id},
            operacion,
        )

    def buscar_faq(self, tema: str) -> str:
        """Consulta devoluciones, envío, garantía o descuentos."""

        def operacion():
            if not isinstance(tema, str):
                return (
                    "ERROR_VALIDACION: Tema inválido."
                )

            limpio = tema.strip()

            if not limpio or len(limpio) > 200:
                return (
                    "ERROR_VALIDACION: Tema inválido."
                )

            return self._original.buscar_faq(
                limpio
            )

        return self._ejecutar(
            "buscar_faq",
            {"tema": tema},
            operacion,
        )

    def abrir_incidencia(
        self, pedido_id: str, motivo: str
    ) -> str:
        """Abre una incidencia para revisión humana."""

        def operacion():
            if not isinstance(pedido_id, str):
                return (
                    "ERROR_VALIDACION: "
                    "Identificador de pedido inválido."
                )

            identificador = str(pedido_id).strip()

            if not re.fullmatch(
                r"[0-9]{1,20}", identificador
            ):
                return (
                    "ERROR_VALIDACION: "
                    "Identificador de pedido inválido."
                )

            if identificador not in self._original.PEDIDOS:
                return (
                    "ERROR_VALIDACION: No existe "
                    f"el pedido {identificador}. "
                    "No se ha abierto ninguna incidencia."
                )

            if not isinstance(motivo, str):
                return (
                    "ERROR_VALIDACION: Motivo inválido."
                )

            limpio = motivo.strip()

            if not limpio or len(limpio) > 500:
                return (
                    "ERROR_VALIDACION: Motivo inválido."
                )

            clave = (
                identificador,
                normalizar(limpio),
            )

            if clave in self._incidencias_por_clave:
                anterior = (
                    self._incidencias_por_clave[clave]
                )

                return (
                    "INCIDENCIA_EXISTENTE: "
                    f"{anterior} "
                    "No se ha creado un duplicado."
                )

            resultado = self._original.abrir_incidencia(
                identificador,
                limpio,
            )

            self._incidencias_por_clave[clave] = (
                resultado
            )

            return (
                f"{resultado} "
                "Pendiente de revisión humana. "
                "No implica aprobación de la devolución."
            )

        return self._ejecutar(
            "abrir_incidencia",
            {
                "pedido_id": pedido_id,
                "motivo": motivo,
            },
            operacion,
        )
