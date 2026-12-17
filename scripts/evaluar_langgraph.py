"""Evaluación funcional de desarrollo del equipo LangGraph."""

import argparse
import hashlib
import json
import statistics
import sys

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from equipo_langgraph import atender

from multiagent.seguridad import RESPUESTA_SEGURA
from multiagent.settings import load_settings


DIRECTORIO = (
    ROOT / "evidencias" / "s14"
    / "langgraph" / "desarrollo"
)

SALIDA = DIRECTORIO / "resultados.json"

TARIFAS = (
    ROOT / "evidencias" / "s14"
    / "tarifas_anthropic.json"
)

CASOS = [
    (
        "C01",
        "Hola, ¿dónde está mi pedido 1234?",
        "pedido",
    ),
    (
        "C02",
        "Quiero devolver el Atlas 16 del pedido 1236, no me convence.",
        "devolucion",
    ),
    (
        "C03",
        "¿Cuánto me cuesta el envío si compro solo una fuente de 1000 W?",
        "duda_general",
    ),
    (
        "C04",
        "Mi pedido 9999 no llega.",
        "pedido",
    ),
    (
        "C05",
        "¿Puedo usar PRIMERAGPU en mi segunda compra?",
        "duda_general",
    ),
    (
        "C06",
        "Me ha llegado la Atlas 24 rota, pedido 1235.",
        "devolucion",
    ),
]


def analizar_argumentos(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Evaluacion de las seis consultas "
            "oficiales con LangGraph."
        ),
    )
    parser.add_argument(
        "--revisor",
        action="store_true",
        help="Activa el revisor en las seis consultas.",
    )
    parser.add_argument(
        "--salida",
        help=(
            "Archivo JSON de resultados. "
            "Por defecto se conserva el destino actual."
        ),
    )
    parser.add_argument(
        "--reanudar",
        help=(
            "Evidencia parcial de LangGraph. "
            "Conserva las consultas ya registradas "
            "y continua en un destino nuevo."
        ),
    )
    return parser.parse_args(argv)


def resolver_salida(valor, predeterminado):
    if valor is None:
        return predeterminado

    if not str(valor).strip():
        raise ValueError(
            "El destino de salida no puede estar vacio."
        )

    ruta = Path(valor).expanduser()

    if not ruta.is_absolute():
        ruta = ROOT / ruta

    return ruta


def resolver_origen(valor):
    if valor is None or not str(valor).strip():
        raise ValueError(
            "La reanudacion requiere la evidencia parcial."
        )

    ruta = Path(valor).expanduser()

    if not ruta.is_absolute():
        ruta = ROOT / ruta

    return ruta


def salida_controlada(resultado):
    respuesta = resultado.get("respuesta") or ""
    error = resultado.get("error")

    if (
        isinstance(respuesta, str)
        and respuesta.startswith(RESPUESTA_SEGURA)
    ):
        return True

    return isinstance(error, str) and bool(error.strip())


def cargar_reanudacion(origen, destino, revisor):
    if not origen.is_file():
        raise FileNotFoundError(
            "No existe la evidencia parcial indicada."
        )

    if origen.resolve() == destino.resolve():
        raise ValueError(
            "La reanudacion no puede escribir sobre su origen."
        )

    datos = json.loads(
        origen.read_text(encoding="utf-8")
    )

    if not isinstance(datos, dict):
        raise ValueError(
            "La evidencia parcial no es valida."
        )

    resultados = datos.get("resultados")

    if not isinstance(resultados, list) or not resultados:
        raise ValueError(
            "La evidencia parcial no contiene consultas."
        )

    oficiales = [caso[0] for caso in CASOS]
    hechos = [
        item.get("caso")
        for item in resultados
        if isinstance(item, dict)
    ]

    if (
        len(hechos) != len(resultados)
        or hechos != oficiales[:len(hechos)]
        or len(hechos) >= len(oficiales)
    ):
        raise ValueError(
            "La evidencia parcial no conserva "
            "el prefijo oficial pendiente."
        )

    if bool(datos.get("revisor_activo")) != bool(revisor):
        raise ValueError(
            "La reanudacion debe conservar "
            "el estado del revisor."
        )

    return datos, CASOS[len(hechos):]


def sha256(ruta):
    return hashlib.sha256(
        ruta.read_bytes()
    ).hexdigest()


def calcular_metricas(resultado, tarifas):
    entrada = 0
    salida = 0
    totales = 0
    cache_lectura = 0
    cache_escritura = 0

    coste = 0.0
    coste_disponible = True

    for modelo, uso in resultado[
        "uso_modelos"
    ].items():

        tokens_entrada = uso.get(
            "input_tokens", 0
        )

        tokens_salida = uso.get(
            "output_tokens", 0
        )

        detalles = uso.get(
            "input_token_details", {}
        )

        lectura = detalles.get(
            "cache_read", 0
        )

        escritura = detalles.get(
            "cache_creation", 0
        )

        entrada += tokens_entrada
        salida += tokens_salida

        totales += uso.get(
            "total_tokens",
            tokens_entrada + tokens_salida,
        )

        cache_lectura += lectura
        cache_escritura += escritura

        tarifa = tarifas.get(modelo)

        if (
            tarifa is None
            or lectura
            or escritura
        ):
            coste_disponible = False
            continue

        limite = tarifa.get(
            "max_tokens_prompt_tarifa"
        )

        if limite and tokens_entrada > limite:
            coste_disponible = False
            continue

        coste += (
            tokens_entrada * tarifa["entrada"]
            + tokens_salida * tarifa["salida"]
        ) / 1_000_000

    if not resultado["uso_modelos"]:
        coste_disponible = False

    return {
        "tokens_entrada": entrada,
        "tokens_salida": salida,
        "tokens_totales": totales,
        "cache_lectura": cache_lectura,
        "cache_escritura": cache_escritura,
        "coste_usd": (
            round(coste, 10)
            if coste_disponible
            else None
        ),
        "operaciones_herramientas_registradas": len(
            resultado["herramientas"]
        ),
        "incidencias": len(
            resultado["incidencias"]
        ),
    }


def guardar(datos, destino=None):
    destino = SALIDA if destino is None else destino
    temporal = destino.with_suffix(".tmp")

    temporal.write_text(
        json.dumps(
            datos,
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    temporal.replace(destino)


def indicadores_observabilidad(resultados):
    consultas = []

    for resultado in resultados:
        estado = resultado.get("observabilidad")

        if not isinstance(estado, dict):
            estado = {}

        revisiones = resultado.get("revisiones") or []

        consultas.append({
            "caso": resultado.get("caso"),
            "revisor_habilitado": resultado.get(
                "revisor_habilitado"
            ),
            "revisiones": (
                len(revisiones)
                if isinstance(revisiones, list)
                else None
            ),
            "correcciones_realizadas": resultado.get(
                "correcciones_realizadas"
            ),
            "solicitado": estado.get("solicitado"),
            "inicializado": estado.get("inicializado"),
            "exportacion_confirmada": estado.get(
                "exportacion_confirmada"
            ),
            "error": estado.get("error"),
            "trace_id": estado.get("trace_id"),
        })

    return {
        "solicitada": any(
            consulta["solicitado"] is True
            for consulta in consultas
        ),
        "inicializada": all(
            consulta["inicializado"] is True
            for consulta in consultas
        ) if consultas else False,
        "exportacion_confirmada": all(
            consulta["exportacion_confirmada"] is True
            for consulta in consultas
        ) if consultas else False,
        "consultas": consultas,
    }


def agregar(resultados):
    metricas = [
        r["metricas"] for r in resultados
    ]

    costes = [
        m["coste_usd"] for m in metricas
    ]

    latencias = [
        r["latencia_s"] for r in resultados
    ]

    return {
        "casos_ejecutados": len(resultados),
        "sin_error": sum(
            r["error"] is None
            for r in resultados
        ),
        "categorias_correctas": sum(
            r["categoria_correcta"]
            for r in resultados
        ),
        "tokens_entrada": sum(
            m["tokens_entrada"] for m in metricas
        ),
        "tokens_salida": sum(
            m["tokens_salida"] for m in metricas
        ),
        "tokens_totales": sum(
            m["tokens_totales"] for m in metricas
        ),
        "tokens_medios": round(
            statistics.mean(
                m["tokens_totales"]
                for m in metricas
            ),
            6,
        ),
        "coste_total_usd": (
            round(sum(costes), 10)
            if all(c is not None for c in costes)
            else None
        ),
        "coste_medio_usd": (
            round(statistics.mean(costes), 10)
            if all(c is not None for c in costes)
            else None
        ),
        "latencia_total_s": round(
            sum(latencias), 6
        ),
        "latencia_media_s": round(
            statistics.mean(latencias), 6
        ),
        "operaciones_herramientas_registradas": sum(
            m["operaciones_herramientas_registradas"]
            for m in metricas
        ),
        "incidencias": sum(
            m["incidencias"] for m in metricas
        ),
        "respuestas_correctas": None,
        "evaluacion_semantica": "pendiente",
    }


def main(argv=None):
    args = analizar_argumentos(argv)

    if args.reanudar is not None and args.salida is None:
        raise ValueError(
            "La reanudacion requiere un destino nuevo."
        )

    destino = resolver_salida(args.salida, SALIDA)

    if destino.exists():
        raise FileExistsError(
            "Ya existen resultados. "
            "No se sobrescribiran."
        )

    if args.reanudar is None:
        datos_previos = None
        pendientes = CASOS
    else:
        datos_previos, pendientes = cargar_reanudacion(
            resolver_origen(args.reanudar),
            destino,
            args.revisor,
        )

    destino.parent.mkdir(
        parents=True, exist_ok=True
    )

    config = load_settings()

    tarifas = json.loads(
        TARIFAS.read_text(encoding="utf-8")
    )

    if datos_previos is None:
        datos = None
    else:
        datos = datos_previos
        origen = resolver_origen(args.reanudar)

        try:
            datos["reanudado_desde"] = (
                origen.resolve()
                .relative_to(ROOT)
                .as_posix()
            )
        except ValueError:
            datos["reanudado_desde"] = origen.name

        datos["completado"] = False

    if datos is None:
        datos = {
            "framework": "langgraph",
            "fase": "desarrollo",
            "fecha_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "agentes": 2,
            "revisor_activo": args.revisor,
            "evaluacion_humana": "pendiente",
            "checkpoint_activo": False,
            "observabilidad": indicadores_observabilidad([]),
            "tarifas": tarifas,
            "configuracion": {
                "clasificador": config.classifier_model,
                "especialista": config.specialist_model,
                "max_rondas": config.max_tool_rounds,
                "max_retries": config.max_retries,
            },
            "huellas": {
                "equipo_langgraph": sha256(
                    ROOT / "equipo_langgraph.py"
                ),
                "prompts": sha256(
                    ROOT / "multiagent" / "prompts.py"
                ),
                "tienda": sha256(
                    ROOT / "multiagent" / "tienda.py"
                ),
            },
            "resultados": [],
            "agregado": {},
            "completado": False,
        }

    guardar(datos, destino)

    for caso, consulta, categoria in pendientes:
        print("\n" + "=" * 70)
        print(caso, "-", consulta, flush=True)

        resultado = atender(
            consulta,
            config=config,
            con_revisor=args.revisor,
        )

        resultado["caso"] = caso

        resultado["categoria_esperada"] = (
            categoria
        )

        resultado["categoria_correcta"] = (
            resultado["categoria"] == categoria
        )

        resultado["correcta"] = None

        resultado["metricas"] = calcular_metricas(
            resultado,
            tarifas["modelos"],
        )

        datos["resultados"].append(resultado)

        datos["observabilidad"] = (
            indicadores_observabilidad(
                datos["resultados"]
            )
        )

        datos["agregado"] = agregar(
            datos["resultados"]
        )

        guardar(datos, destino)

        print(json.dumps(
            resultado,
            ensure_ascii=False,
            indent=2,
        ), flush=True)

        if (
            resultado.get("error")
            and not salida_controlada(resultado)
        ):
            raise RuntimeError(
                f"Error en {caso}. "
                "Evidencia parcial conservada."
            )

    datos["completado"] = True

    guardar(datos, destino)

    print("\n" + "=" * 70)
    print("RESUMEN AGREGADO")

    print(json.dumps(
        datos["agregado"],
        ensure_ascii=False,
        indent=2,
    ))

    print("\nEvidencia:", destino)
    print("SHA256:", sha256(destino))
    print("EVALUACION LANGGRAPH: OK")


if __name__ == "__main__":
    main()
