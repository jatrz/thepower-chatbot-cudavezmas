"""Evaluación instrumentada del agente docente sin modificar su código."""

import hashlib
import importlib.util
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "referencias/s14/agente_cuda.py"
DESTINO = ROOT / "evidencias/s14/baseline"

load_dotenv(
    Path.home() / ".config/thepower-cudavezmas/.env.s14",
    override=True,
)

import anthropic

CONSULTAS = [
    (
        "C01",
        "Hola, ¿dónde está mi pedido 1234?",
    ),
    (
        "C02",
        "Quiero devolver el Atlas 16 del pedido 1236, no me convence.",
    ),
    (
        "C03",
        "¿Cuánto me cuesta el envío si compro solo una fuente de 1000 W?",
    ),
    (
        "C04",
        "Mi pedido 9999 no llega.",
    ),
    (
        "C05",
        "¿Puedo usar PRIMERAGPU en mi segunda compra?",
    ),
    (
        "C06",
        "Me ha llegado la Atlas 24 rota, pedido 1235.",
    ),
]

# Tarifas provisionales del enunciado, USD por millón.
PRECIO_ENTRADA = 4.0
PRECIO_SALIDA = 20.0

spec = importlib.util.spec_from_file_location(
    "agente_cuda_original", ORIGINAL
)

tienda = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tienda)

sha_original = hashlib.sha256(
    ORIGINAL.read_bytes()
).hexdigest()

cliente_real = anthropic.Anthropic(
    max_retries=0,
    timeout=90.0,
)

create_real = cliente_real.messages.create

resultados = []

DESTINO.mkdir(parents=True, exist_ok=True)

fecha = datetime.now(timezone.utc).isoformat()


def guardar():
    informe = {
        "fecha_utc": fecha,
        "framework": "monoagente_original",
        "modelo": tienda.MODELO,
        "sha256_original": sha_original,
        "tarifas": {
            "fuente": "Enunciado docente; pendientes de verificacion",
            "entrada_usd_millon": PRECIO_ENTRADA,
            "salida_usd_millon": PRECIO_SALIDA,
        },
        "resultados": resultados,
    }

    ruta = DESTINO / "resultados.json"
    temporal = ruta.with_suffix(".tmp")

    temporal.write_text(
        json.dumps(
            informe,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporal.replace(ruta)


if (DESTINO / "resultados.json").exists():
    raise SystemExit(
        "Ya existen resultados. No se sobrescribiran."
    )


for identificador, consulta in CONSULTAS:

    llamadas = []
    herramientas = []
    tienda.INCIDENCIAS.clear()

    def create_instrumentado(*args, **kwargs):
        inicio = time.perf_counter()

        respuesta = create_real(*args, **kwargs)

        llamadas.append({
            "modelo": respuesta.model,
            "tokens_entrada": respuesta.usage.input_tokens,
            "tokens_salida": respuesta.usage.output_tokens,
            "cache_creation_input_tokens": getattr(
                respuesta.usage,
                "cache_creation_input_tokens",
                0,
            ) or 0,
            "cache_read_input_tokens": getattr(
                respuesta.usage,
                "cache_read_input_tokens",
                0,
            ) or 0,
            "latencia_s": round(
                time.perf_counter() - inicio, 6
            ),
            "stop_reason": respuesta.stop_reason,
        })

        return respuesta

    def instrumentar_herramienta(nombre, funcion):
        def ejecutar(**kwargs):
            inicio = time.perf_counter()
            salida = funcion(**kwargs)

            herramientas.append({
                "nombre": nombre,
                "argumentos": kwargs,
                "resultado": salida,
                "latencia_s": round(
                    time.perf_counter() - inicio, 6
                ),
            })

            return salida

        return ejecutar

    funciones = {
        nombre: instrumentar_herramienta(nombre, funcion)
        for nombre, funcion in tienda.FUNCIONES.items()
    }

    print(f"\n{'=' * 65}")
    print(f"{identificador}: {consulta}")
    print("=" * 65)

    inicio = time.perf_counter()
    error = None
    respuesta = None

    try:
        with (
            patch.object(
                cliente_real.messages,
                "create",
                side_effect=create_instrumentado,
            ),
            patch.object(
                tienda.anthropic,
                "Anthropic",
                return_value=cliente_real,
            ),
            patch.object(tienda, "FUNCIONES", funciones),
        ):
            respuesta = tienda.atender(consulta)

    except Exception as exc:
        error = type(exc).__name__

    latencia = time.perf_counter() - inicio

    entrada = sum(
        x["tokens_entrada"] for x in llamadas
    )

    salida = sum(
        x["tokens_salida"] for x in llamadas
    )

    cache = sum(
        x["cache_creation_input_tokens"]
        + x["cache_read_input_tokens"]
        for x in llamadas
    )

    coste = (
        entrada * PRECIO_ENTRADA
        + salida * PRECIO_SALIDA
    ) / 1_000_000

    resultado = {
        "id": identificador,
        "consulta": consulta,
        "respuesta": respuesta,
        "error": error,
        "tokens_entrada": entrada,
        "tokens_salida": salida,
        "tokens_totales": entrada + salida + cache,
        "tokens_cache": cache,
        "coste_estimado_usd": round(coste, 8)
        if not cache else None,
        "latencia_s": round(latencia, 6),
        "numero_llamadas": len(llamadas),
        "llamadas": llamadas,
        "herramientas": herramientas,
        "incidencias": list(tienda.INCIDENCIAS),
        "evaluacion_correctitud": None,
    }

    resultados.append(resultado)
    guardar()

    print("\nRespuesta:")
    print(respuesta or error)

    print("\nMetricas:")
    print("Tokens entrada:", entrada)
    print("Tokens salida:", salida)
    print("Tokens cache:", cache)
    print("Llamadas LLM:", len(llamadas))
    print("Herramientas:", len(herramientas))
    print("Incidencias:", len(tienda.INCIDENCIAS))
    print(f"Latencia: {latencia:.3f} s")

    if cache:
        print("Coste pendiente: uso de cache detectado")
    else:
        print(f"Coste estimado: {coste:.8f} USD")

    if error:
        print("Evaluacion interrumpida por error.")
        break

tienda.INCIDENCIAS.clear()
cliente_real.close()

print("\n=== RESUMEN MONOAGENTE ===")

n = len(resultados)

print("Consultas ejecutadas:", n)
print(
    "Consultas sin excepciones:",
    sum(r["error"] is None for r in resultados),
)
print(
    "Tokens totales:",
    sum(r["tokens_totales"] for r in resultados),
)
print(
    "Llamadas totales:",
    sum(r["numero_llamadas"] for r in resultados),
)

if all(
    r["coste_estimado_usd"] is not None
    for r in resultados
):
    total = sum(
        r["coste_estimado_usd"]
        for r in resultados
    )
    print(f"Coste total estimado: {total:.8f} USD")
    print(f"Coste medio estimado: {total/n:.8f} USD")

print(
    "Tokens medios:",
    round(
        sum(r["tokens_totales"] for r in resultados) / n,
        2,
    ),
)

print(
    "Latencia media:",
    round(
        sum(r["latencia_s"] for r in resultados) / n,
        3,
    ),
    "s",
)

assert hashlib.sha256(
    ORIGINAL.read_bytes()
).hexdigest() == sha_original

print("Integridad del agente original: OK")
print("Evidencia:", DESTINO / "resultados.json")
print("Correctitud semantica: pendiente de evaluacion")

if n != len(CONSULTAS) or any(
    r["error"] for r in resultados
):
    raise SystemExit(1)

print("EVALUACION MONOAGENTE: OK")
