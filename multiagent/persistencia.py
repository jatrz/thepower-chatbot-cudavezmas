"""Persistencia local de checkpoints LangGraph mediante SQLite."""

import re
import sqlite3

from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver


ROOT = Path(__file__).resolve().parents[1]

RUTA_CHECKPOINTS = ROOT / "checkpoints" / "s14.sqlite"

PATRON_THREAD = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}"
)


class ThreadExistenteError(ValueError):
    """El thread ya contiene checkpoints."""


class ThreadNoEncontradoError(LookupError):
    """No existe un checkpoint para el thread solicitado."""


def validar_thread_id(thread_id: str) -> str:
    """Valida un identificador sin normalizarlo silenciosamente."""

    if (
        not isinstance(thread_id, str)
        or PATRON_THREAD.fullmatch(thread_id) is None
    ):
        raise ValueError(
            "thread_id invalido: utiliza entre 1 y 128 "
            "caracteres alfanumericos ASCII, puntos, "
            "guiones o guiones bajos."
        )

    return thread_id


def generar_thread_id() -> str:
    """Genera un identificador independiente para una consulta."""

    return f"s14-{uuid4().hex}"


def configuracion_thread(thread_id: str) -> dict:
    """Construye la configuracion de persistencia de LangGraph."""

    return {
        "configurable": {
            "thread_id": validar_thread_id(thread_id),
            "checkpoint_ns": "",
        }
    }


def resolver_ruta(
    ruta: str | Path | None = None,
) -> Path:
    """Resuelve la ruta de una base de datos local."""

    if ruta is None:
        return RUTA_CHECKPOINTS

    if not isinstance(ruta, (str, Path)):
        raise TypeError("Ruta SQLite invalida.")

    if isinstance(ruta, str) and not ruta.strip():
        raise ValueError("Ruta SQLite vacia.")

    if str(ruta) == ":memory:":
        raise ValueError(
            "La persistencia requiere un archivo SQLite."
        )

    return Path(ruta).expanduser().resolve()


@contextmanager
def abrir_checkpointer(
    ruta: str | Path | None = None,
    *,
    crear: bool = True,
):
    """Abre SQLite y garantiza el cierre de la conexion."""

    archivo = resolver_ruta(ruta)

    if crear:
        archivo.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with SqliteSaver.from_conn_string(
            str(archivo)
        ) as saver:
            saver.setup()
            yield saver

    else:
        if not archivo.is_file():
            raise FileNotFoundError(
                "No existe la base de checkpoints."
            )

        # La recuperacion abre SQLite en modo solo lectura.
        # No se ejecutan nodos ni se crean checkpoints.

        conexion = sqlite3.connect(
            archivo.as_uri() + "?mode=ro",
            uri=True,
            check_same_thread=False,
        )

        try:
            tablas = {
                fila[0]
                for fila in conexion.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table'"
                )
            }

            if not {"checkpoints", "writes"} <= tablas:
                raise ValueError(
                    "Base SQLite sin esquema de checkpoints."
                )

            saver = SqliteSaver(conexion)

            # El esquema ya existe. Evitar que setup intente
            # ejecutar DDL o modificar el modo del journal.

            saver.is_setup = True

            yield saver

        finally:
            conexion.close()


def exigir_thread_nuevo(
    saver: SqliteSaver,
    thread_id: str,
) -> dict:
    """Impide reutilizar un thread con estado persistido."""

    config = configuracion_thread(thread_id)

    if saver.get_tuple(config) is not None:
        raise ThreadExistenteError(
            f"El thread {thread_id} ya existe. "
            "Utiliza la recuperacion o un identificador nuevo."
        )

    return config


def recuperar_checkpoint(
    thread_id: str,
    ruta: str | Path | None = None,
) -> dict:
    """Recupera el ultimo checkpoint sin construir el grafo."""

    config = configuracion_thread(thread_id)

    with abrir_checkpointer(
        ruta,
        crear=False,
    ) as saver:

        registro = saver.get_tuple(config)

        if registro is None:
            raise ThreadNoEncontradoError(
                f"No existe el thread {thread_id}."
            )

        checkpoint = registro.checkpoint

        valores = checkpoint.get(
            "channel_values",
            {},
        )

        historial = list(saver.list(config))

        return {
            "thread_id": thread_id,
            "checkpoint_id": checkpoint["id"],
            "fecha_checkpoint": checkpoint["ts"],
            "numero_checkpoints": len(historial),
            "valores": valores,
            "metadata": registro.metadata,
        }
