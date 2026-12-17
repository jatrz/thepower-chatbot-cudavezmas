"""Evaluacion funcional reproducible de CrewAI."""

import argparse
import hashlib
import json
import sys

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from equipo_crewai import atender

from multiagent.seguridad import RESPUESTA_SEGURA
from multiagent.settings import load_settings

from multiagent.metricas import resumir_crewai


CASOS = [
    (
        "C01",
        "Hola, ¿dónde está mi pedido 1234?",
        "pedido",
    ),
    (
        "C02",
        "Quiero devolver el Atlas 16 del pedido 1236, "
        "no me convence.",
        "devolucion",
    ),
    (
        "C03",
        "¿Cuánto me cuesta el envío si compro solo "
        "una fuente de 1000 W?",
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

TARIFAS = ROOT / (
    "evidencias/s14/tarifas_anthropic_v2.json"
)

DESTINO = ROOT / (
    "evidencias/s14/crewai/desarrollo/resultados.json"
)


def analizar_argumentos(argv=None):
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ejecutar",
        action="store_true",
        help="Autoriza llamadas reales a Anthropic.",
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


def salida_controlada(resultado):
    respuesta = resultado.get("respuesta") or ""
    error = resultado.get("error")

    if (
        isinstance(respuesta, str)
        and respuesta.startswith(RESPUESTA_SEGURA)
    ):
        return True

    return isinstance(error, str) and bool(error.strip())


def sha256(ruta):
    return hashlib.sha256(
        ruta.read_bytes()
    ).hexdigest()


def guardar(destino, datos):
    temporal = destino.with_suffix(".json.tmp")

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
    n = len(resultados)

    if not n:
        return {}

    resumen = {
        "casos": n,
        "sin_error": sum(
            r["error"] is None
            for r in resultados
        ),
        "categorias_correctas": sum(
            r["categoria_correcta"]
            for r in resultados
        ),
        "correctitud_semantica": "pendiente",
    }

    campos = (
        "tokens_entrada",
        "tokens_entrada_sin_cache",
        "tokens_salida",
        "tokens_lectura_cache",
        "tokens_escritura_cache",
        "tokens_totales",
        "solicitudes_exitosas",
        "herramientas",
        "incidencias",
        "latencia_s",
        "coste_usd",
    )

    for campo in campos:
        valores = [
            r.get("metricas", {}).get(campo)
            for r in resultados
        ]

        total = (
            round(sum(valores), 10)
            if all(v is not None for v in valores)
            else None
        )

        resumen[campo] = total

    for campo in (
        "tokens_totales",
        "latencia_s",
        "coste_usd",
    ):
        total = resumen[campo]

        resumen[f"media_{campo}"] = (
            round(total / n, 10)
            if total is not None
            else None
        )

    return resumen


def main(argv=None):
    args = analizar_argumentos(argv)
    destino = resolver_salida(args.salida, DESTINO)

    tarifas = json.loads(
        TARIFAS.read_text(encoding="utf-8")
    )

    if not args.ejecutar:
        print("MODO OFFLINE: sin llamadas a modelos")

        for caso in CASOS:
            print(*caso, sep=" | ")

        print("Casos:", len(CASOS))
        print("Destino:", destino)
        print("Tarifas:", TARIFAS)

        return 0

    if destino.exists():
        raise FileExistsError(destino)

    config = load_settings()

    datos = {
        "framework": "crewai",
        "fase": "desarrollo",
        "fecha_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "agentes": 2,
        "revisor": args.revisor,
        "evaluacion_humana": "pendiente",
        "checkpoint": False,
        "observabilidad": indicadores_observabilidad([]),
        "cache_herramientas": False,
        "cache_prompts": "nativa del proveedor",
        "ttl_cache_estimado_s": 300,
        "configuracion": {
            "clasificador": config.classifier_model,
            "especialista": config.specialist_model,
            "max_iter_clasificador": 2,
            "max_iter_especialista": (
                config.max_tool_rounds + 2
            ),
            "max_retries": config.max_retries,
        },
        "sha256": {
            archivo: sha256(ROOT / archivo)
            for archivo in (
                "equipo_crewai.py",
                "multiagent/prompts.py",
                "multiagent/tienda.py",
                "multiagent/herramientas_crewai.py",
                "multiagent/metricas.py",
                "evidencias/s14/tarifas_anthropic_v2.json",
            )
        },
        "resultados": [],
        "agregado": {},
        "completado": False,
    }

    destino.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    guardar(destino, datos)

    for caso, consulta, esperada in CASOS:
        print(f"\n=== {caso}: {consulta} ===")

        resultado = atender(
            consulta,
            config=config,
            con_revisor=args.revisor,
        )

        resultado["caso"] = caso

        resultado["categoria_esperada"] = esperada

        resultado["categoria_correcta"] = (
            resultado["categoria"] == esperada
        )

        resultado["correcta"] = None

        try:
            resultado["metricas"] = resumir_crewai(
                resultado,
                tarifas,
            )
        except (ValueError, KeyError, TypeError) as exc:
            resultado["metricas"] = {}
            resultado["error_evaluacion"] = str(exc)

        datos["resultados"].append(resultado)

        datos["observabilidad"] = (
            indicadores_observabilidad(
                datos["resultados"]
            )
        )

        datos["agregado"] = agregar(
            datos["resultados"]
        )

        guardar(destino, datos)

        print(json.dumps(
            resultado,
            ensure_ascii=False,
            indent=2,
        ))

        if (
            not salida_controlada(resultado)
            and (
                resultado["error"] is not None
                or resultado.get("error_evaluacion")
                or resultado["metricas"].get(
                    "coste_usd"
                ) is None
                or resultado["metricas"].get(
                    "tokens_totales", 0
                ) <= 0
            )
        ):
            print("Evaluacion detenida. Evidencia conservada.")
            return 1

    datos["completado"] = True

    guardar(destino, datos)

    print("\n=== RESUMEN AGREGADO ===")

    print(json.dumps(
        datos["agregado"],
        ensure_ascii=False,
        indent=2,
    ))

    print("\nSHA256:", sha256(destino))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
