"""Pruebas offline de persistencia SQLite y recuperacion."""

import json
import socket
import sqlite3
import sys

from dataclasses import replace

import pytest

from langchain_core.messages import AIMessage

import equipo_langgraph as modulo

from multiagent.settings import load_settings

from multiagent.persistencia import (
    ThreadExistenteError,
    ThreadNoEncontradoError,
    abrir_checkpointer,
    configuracion_thread,
    exigir_thread_nuevo,
    generar_thread_id,
    recuperar_checkpoint,
    resolver_ruta,
    validar_thread_id,
)


CONSULTA_C01 = (
    "Hola, ¿dónde está mi pedido 1234?"
)

CONSULTA_C02 = (
    "Quiero devolver el Atlas 16 "
    "del pedido 1236, no me convence."
)


@pytest.fixture(autouse=True)
def sin_red(monkeypatch):
    def bloquear(*args, **kwargs):
        raise AssertionError("Acceso a red bloqueado")

    monkeypatch.setattr(
        socket.socket, "connect", bloquear
    )

    monkeypatch.setattr(
        socket.socket, "connect_ex", bloquear
    )


@pytest.fixture
def config():
    return replace(
        load_settings(require_api_key=False),
        api_key="offline-test-no-real-key",
        langfuse_enabled=False,
    )


@pytest.fixture
def llamadas():
    return []


class ModeloSimulado:

    def __init__(self, rol, respuestas, llamadas):
        self.rol = rol
        self.respuestas = list(respuestas)
        self.llamadas = llamadas

    def bind_tools(self, herramientas, **kwargs):
        assert self.rol == "especialista"

        assert {
            h.name for h in herramientas
        } == {
            "consultar_pedido",
            "buscar_faq",
            "abrir_incidencia",
        }

        return self

    def invoke(self, mensajes, *args, **kwargs):
        self.llamadas.append(self.rol)

        assert self.respuestas, self.rol

        return self.respuestas.pop(0)


def texto(contenido):
    return AIMessage(
        content=contenido,
        response_metadata={
            "stop_reason": "end_turn",
        },
    )


def herramienta(nombre, argumentos, identificador):
    return AIMessage(
        content="",
        tool_calls=[{
            "name": nombre,
            "args": argumentos,
            "id": identificador,
            "type": "tool_call",
        }],
        response_metadata={
            "stop_reason": "tool_use",
        },
    )


def modelos_c01(llamadas):
    return (
        ModeloSimulado(
            "clasificador",
            [texto("pedido")],
            llamadas,
        ),
        ModeloSimulado(
            "especialista",
            [
                herramienta(
                    "consultar_pedido",
                    {"pedido_id": "1234"},
                    "call-c01-pedido",
                ),
                texto(
                    "Pedido 1234: Atlas 16 enviado "
                    "por RayoExpress. Entrega prevista "
                    "el 16/12/2026."
                ),
            ],
            llamadas,
        ),
    )


def modelos_c02(llamadas):
    return (
        ModeloSimulado(
            "clasificador",
            [texto("devolucion")],
            llamadas,
        ),
        ModeloSimulado(
            "especialista",
            [
                herramienta(
                    "consultar_pedido",
                    {"pedido_id": "1236"},
                    "call-c02-pedido",
                ),
                herramienta(
                    "buscar_faq",
                    {"tema": "devoluciones"},
                    "call-c02-faq",
                ),
                herramienta(
                    "abrir_incidencia",
                    {
                        "pedido_id": "1236",
                        "motivo": (
                            "Solicitud de devolucion "
                            "del Atlas 16."
                        ),
                    },
                    "call-c02-incidencia",
                ),
                texto(
                    "INC-0001 abierta. Devolucion "
                    "pendiente de revision humana. "
                    "Plazo de 30 dias para productos "
                    "sin usar y recogida gratuita."
                ),
            ],
            llamadas,
        ),
    )


def prohibido(*args, **kwargs):
    raise AssertionError(
        "Operacion prohibida durante recuperacion"
    )


def bloquear_agentes(monkeypatch):
    for nombre in (
        "crear_modelos",
        "crear_revisor",
        "construir_grafo",
        "load_settings",
        "Tienda",
    ):
        monkeypatch.setattr(
            modulo, nombre, prohibido
        )


@pytest.fixture
def c01(monkeypatch, config, llamadas, tmp_path):
    ruta = tmp_path / "prueba.sqlite"

    monkeypatch.setattr(
        modulo,
        "crear_modelos",
        lambda *a, **k: modelos_c01(llamadas),
    )

    resultado = modulo.atender(
        CONSULTA_C01,
        config=config,
        persistir=True,
        thread_id="thread-C01",
        ruta_db=ruta,
    )

    assert resultado["error"] is None

    return ruta, resultado


@pytest.fixture
def c02(monkeypatch, config, llamadas, tmp_path):
    ruta = tmp_path / "prueba.sqlite"

    monkeypatch.setattr(
        modulo,
        "crear_modelos",
        lambda *a, **k: modelos_c02(llamadas),
    )

    monkeypatch.setattr(
        modulo,
        "crear_revisor",
        lambda *a, **k: ModeloSimulado(
            "revisor",
            [texto(
                '{"aprobada": true, "comentarios": ""}'
            )],
            llamadas,
        ),
    )

    resultado = modulo.atender(
        CONSULTA_C02,
        config=config,
        con_revisor=True,
        persistir=True,
        thread_id="thread-C02",
        ruta_db=ruta,
    )

    assert resultado["error"] is None

    return ruta, resultado


@pytest.mark.parametrize("valor", [
    "A",
    "s14-C02",
    "cliente_1236",
    "consulta.001",
    "a" * 128,
])
def test_thread_valido(valor):
    assert validar_thread_id(valor) == valor


@pytest.mark.parametrize("valor", [
    "",
    " ",
    "../ruta",
    "a/b",
    "a b",
    "á",
    "-inicio",
    "a" * 129,
    None,
    123,
    True,
])
def test_thread_invalido(valor):
    with pytest.raises(ValueError):
        validar_thread_id(valor)


def test_identificadores_automaticos():
    valores = {
        generar_thread_id()
        for _ in range(100)
    }

    assert len(valores) == 100

    for valor in valores:
        assert validar_thread_id(valor) == valor


def test_configuracion_thread():
    assert configuracion_thread("thread-A") == {
        "configurable": {
            "thread_id": "thread-A",
            "checkpoint_ns": "",
        }
    }


@pytest.mark.parametrize("ruta", [
    "",
    " ",
    ":memory:",
])
def test_ruta_invalida(ruta):
    with pytest.raises(ValueError):
        resolver_ruta(ruta)


def test_base_inexistente(tmp_path):
    ruta = tmp_path / "no-existe.sqlite"

    with pytest.raises(FileNotFoundError):
        recuperar_checkpoint("thread-A", ruta)

    assert not ruta.exists()


def test_base_sin_esquema(tmp_path):
    ruta = tmp_path / "vacia.sqlite"

    conexion = sqlite3.connect(ruta)
    conexion.close()

    antes = ruta.read_bytes()

    with pytest.raises(ValueError):
        recuperar_checkpoint("thread-A", ruta)

    assert ruta.read_bytes() == antes


def test_conexion_escritura_cerrada(tmp_path):
    ruta = tmp_path / "prueba.sqlite"

    with abrir_checkpointer(ruta) as saver:
        assert saver.conn.execute(
            "SELECT 1"
        ).fetchone()[0] == 1

    with pytest.raises(sqlite3.ProgrammingError):
        saver.conn.execute("SELECT 1")


def test_solo_lectura_y_cierre(c01):
    ruta, _ = c01

    antes = ruta.read_bytes()

    with abrir_checkpointer(
        ruta, crear=False
    ) as saver:

        with pytest.raises(sqlite3.OperationalError):
            saver.conn.execute(
                "DELETE FROM checkpoints"
            )

    with pytest.raises(sqlite3.ProgrammingError):
        saver.conn.execute("SELECT 1")

    assert ruta.read_bytes() == antes


def test_c01_persistente(c01, llamadas):
    ruta, resultado = c01

    assert ruta.is_file()
    assert resultado["categoria"] == "pedido"
    assert resultado["clasificacion_valida"]
    assert not resultado["incidencias"]

    assert len(resultado["herramientas"]) == 1

    assert resultado["herramientas"][0][
        "nombre"
    ] == "consultar_pedido"

    assert resultado["persistencia"][
        "checkpoint_id"
    ]

    assert llamadas == [
        "clasificador",
        "especialista",
        "especialista",
    ]


def test_c02_persistente(c02, llamadas):
    _, resultado = c02

    assert resultado["categoria"] == "devolucion"
    assert resultado["revisor_habilitado"]
    assert len(resultado["herramientas"]) == 3

    assert all(
        h["error"] is None
        for h in resultado["herramientas"]
    )

    assert len(resultado["incidencias"]) == 1

    assert resultado["incidencias"][0][
        "numero"
    ] == "INC-0001"

    assert len(resultado["revisiones"]) == 1

    revision = resultado["revisiones"][0]

    assert revision["valida"]
    assert revision["aprobada"]
    assert revision["accion"] == "entregar"

    assert resultado["correcciones_realizadas"] == 0

    assert llamadas.count("clasificador") == 1
    assert llamadas.count("especialista") == 4
    assert llamadas.count("revisor") == 1


@pytest.mark.parametrize("caso", ["c01", "c02"])
def test_recuperacion_identica(
    caso, request, monkeypatch, llamadas
):
    ruta, original = request.getfixturevalue(caso)

    antes = ruta.read_bytes()
    llamadas_antes = list(llamadas)

    bloquear_agentes(monkeypatch)

    recuperado = modulo.recuperar_consulta(
        original["persistencia"]["thread_id"],
        ruta,
    )

    assert recuperado["finalizado"] is True

    assert recuperado["checkpoint_id"] == (
        original["persistencia"]["checkpoint_id"]
    )

    assert recuperado["numero_checkpoints"] >= 3

    for campo in (
        "consulta",
        "categoria",
        "respuesta",
        "herramientas",
        "incidencias",
        "revisiones",
        "correcciones_realizadas",
        "error",
    ):
        assert recuperado[campo] == original[campo]

    assert recuperado["uso_modelos"] == {}
    assert recuperado["agentes_reejecutados"] is False
    assert llamadas == llamadas_antes
    assert ruta.read_bytes() == antes


def test_thread_inexistente(c01):
    ruta, _ = c01

    with pytest.raises(ThreadNoEncontradoError):
        modulo.recuperar_consulta(
            "thread-inexistente", ruta
        )


def test_thread_duplicado(
    c01, monkeypatch, config, llamadas
):
    ruta, _ = c01

    antes = list(llamadas)

    monkeypatch.setattr(
        modulo, "crear_modelos", prohibido
    )

    with pytest.raises(ThreadExistenteError):
        modulo.atender(
            CONSULTA_C01,
            config=config,
            persistir=True,
            thread_id="thread-C01",
            ruta_db=ruta,
        )

    assert llamadas == antes


def test_aislamiento_threads(
    c01, monkeypatch, config, llamadas
):
    ruta, original = c01

    monkeypatch.setattr(
        modulo,
        "crear_modelos",
        lambda *a, **k: modelos_c01(llamadas),
    )

    segundo = modulo.atender(
        "Consulta independiente del pedido 1234",
        config=config,
        persistir=True,
        thread_id="thread-B",
        ruta_db=ruta,
    )

    primero_recuperado = modulo.recuperar_consulta(
        "thread-C01", ruta
    )

    segundo_recuperado = modulo.recuperar_consulta(
        "thread-B", ruta
    )

    assert primero_recuperado["consulta"] == (
        original["consulta"]
    )

    assert segundo_recuperado["consulta"] == (
        segundo["consulta"]
    )

    assert primero_recuperado["consulta"] != (
        segundo_recuperado["consulta"]
    )

    assert primero_recuperado["checkpoint_id"] != (
        segundo_recuperado["checkpoint_id"]
    )


def test_estado_interrumpido(
    config, llamadas, tmp_path, monkeypatch
):
    ruta = tmp_path / "interrumpido.sqlite"

    with abrir_checkpointer(ruta) as saver:

        configuracion = exigir_thread_nuevo(
            saver, "thread-interrumpido"
        )

        app = modulo.construir_grafo(
            config,
            modelos=modelos_c01(llamadas),
            checkpointer=saver,
        )

        app.invoke(
            {
                "consulta": CONSULTA_C01,
                "mensajes": [],
                "rondas_herramientas": 0,
                "respuesta": "",
                "error": None,
            },
            config=configuracion,
            interrupt_after=["clasificador"],
        )

        assert "especialista" in (
            app.get_state(configuracion).next
        )

    bloquear_agentes(monkeypatch)

    recuperado = modulo.recuperar_consulta(
        "thread-interrumpido", ruta
    )

    assert recuperado["finalizado"] is False
    assert recuperado["respuesta"] is None
    assert recuperado["herramientas"] == []
    assert recuperado["incidencias"] == []
    assert llamadas == ["clasificador"]


def test_thread_generado(
    config, llamadas, tmp_path, monkeypatch
):
    ruta = tmp_path / "automatico.sqlite"

    monkeypatch.setattr(
        modulo,
        "crear_modelos",
        lambda *a, **k: modelos_c01(llamadas),
    )

    resultado = modulo.atender(
        CONSULTA_C01,
        config=config,
        persistir=True,
        ruta_db=ruta,
    )

    identificador = resultado[
        "persistencia"
    ]["thread_id"]

    assert identificador.startswith("s14-")
    assert validar_thread_id(identificador)

    assert modulo.recuperar_consulta(
        identificador, ruta
    )["finalizado"]


def test_modo_original(
    config, llamadas, monkeypatch
):
    monkeypatch.setattr(
        modulo,
        "crear_modelos",
        lambda *a, **k: modelos_c01(llamadas),
    )

    resultado = modulo.atender(
        CONSULTA_C01,
        config=config,
    )

    assert resultado["error"] is None
    assert "persistencia" not in resultado


@pytest.mark.parametrize("argumentos", [
    {"thread_id": "thread-A"},
    {"ruta_db": "prueba.sqlite"},
    {"persistir": 1},
])
def test_argumentos_incompatibles(
    config, monkeypatch, argumentos
):
    monkeypatch.setattr(
        modulo, "crear_modelos", prohibido
    )

    with pytest.raises(ValueError):
        modulo.atender(
            CONSULTA_C01,
            config=config,
            **argumentos,
        )


def test_cli_recuperacion(
    c02, monkeypatch, capsys, llamadas
):
    ruta, original = c02

    antes = list(llamadas)

    bloquear_agentes(monkeypatch)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "equipo_langgraph.py",
            "--recuperar", "thread-C02",
            "--db", str(ruta),
            "--json",
        ],
    )

    capsys.readouterr()

    modulo.main()

    salida = json.loads(
        capsys.readouterr().out
    )

    assert salida["operacion"] == "recuperacion"
    assert salida["finalizado"]
    assert salida["respuesta"] == original["respuesta"]
    assert salida["incidencias"] == original["incidencias"]
    assert llamadas == antes


@pytest.mark.parametrize("argumentos", [
    ["--thread-id", "thread-A"],
    ["--db", "prueba.sqlite"],
    ["--recuperar", "thread-A", "--revisor"],
    ["--recuperar", "thread-A", "--persistir"],
    ["--recuperar", "thread-A", "--thread-id", "thread-B"],
])
def test_cli_argumentos_invalidos(
    monkeypatch, argumentos
):
    bloquear_agentes(monkeypatch)

    monkeypatch.setattr(
        sys,
        "argv",
        ["equipo_langgraph.py", *argumentos],
    )

    with pytest.raises(SystemExit) as exc:
        modulo.main()

    assert exc.value.code == 2


# Robustez: recuperación de una respuesta segura.


def test_efectos_secundarios_persistencia(
    monkeypatch,
    sin_red,
    config,
    llamadas,
    tmp_path,
):
    from multiagent.seguridad import (
        respuesta_segura_con_incidencias,
    )


    ruta = tmp_path / "efectos.sqlite"
    thread_id = "thread-efectos-C02"

    monkeypatch.setattr(
        modulo,
        "crear_modelos",
        lambda *a, **k: modelos_c02(llamadas),
    )

    monkeypatch.setattr(
        modulo,
        "crear_revisor",
        lambda *a, **k: ModeloSimulado(
            "revisor",
            [texto("Revision sin JSON valido")],
            llamadas,
        ),
    )

    original = modulo.atender(
        CONSULTA_C02,
        config=config,
        con_revisor=True,
        persistir=True,
        thread_id=thread_id,
        ruta_db=ruta,
    )

    assert original["error"] == "revision_invalida"

    assert len(original["incidencias"]) == 1
    assert len(original["herramientas"]) == 3

    assert original["respuesta"] == (
        respuesta_segura_con_incidencias(
            original["incidencias"]
        )
    )

    assert original["respuesta"].count("INC-0001") == 1

    assert "pedido 1236" in original["respuesta"]

    assert original["correcciones_realizadas"] == 0
    assert len(original["revisiones"]) == 1

    assert not original["revisiones"][0]["valida"]

    assert llamadas.count("clasificador") == 1
    assert llamadas.count("especialista") == 4
    assert llamadas.count("revisor") == 1

    antes = ruta.read_bytes()
    llamadas_antes = list(llamadas)

    bloquear_agentes(monkeypatch)

    recuperado = modulo.recuperar_consulta(
        thread_id,
        ruta,
    )

    assert recuperado["finalizado"] is True

    assert recuperado["checkpoint_id"] == (
        original["persistencia"]["checkpoint_id"]
    )

    for campo in (
        "consulta",
        "categoria",
        "respuesta",
        "herramientas",
        "incidencias",
        "revisiones",
        "correcciones_realizadas",
        "error",
    ):
        assert recuperado[campo] == original[campo]

    assert recuperado["uso_modelos"] == {}
    assert recuperado["agentes_reejecutados"] is False
    assert llamadas == llamadas_antes
    assert ruta.read_bytes() == antes
