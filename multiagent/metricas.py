"""Normalizacion de metricas nativas de CrewAI."""

from decimal import Decimal


CAMPOS_CREWAI = (
    "total_tokens",
    "prompt_tokens",
    "completion_tokens",
    "cached_prompt_tokens",
    "cache_creation_tokens",
    "reasoning_tokens",
    "successful_requests",
)


def normalizar_crewai(uso):
    """Desglosa la entrada sin duplicar tokens de cache."""

    for campo in CAMPOS_CREWAI:
        valor = uso.get(campo)

        if type(valor) is not int or valor < 0:
            raise ValueError(
                f"Metrica invalida: {campo}"
            )

    entrada = uso["prompt_tokens"]
    salida = uso["completion_tokens"]

    lectura = uso["cached_prompt_tokens"]
    escritura = uso["cache_creation_tokens"]

    entrada_normal = entrada - lectura - escritura

    if entrada_normal < 0:
        raise ValueError(
            "Tokens de cache superiores a la entrada"
        )

    if uso["total_tokens"] != entrada + salida:
        raise ValueError(
            "Total de tokens inconsistente"
        )

    return {
        "tokens_entrada": entrada,
        "tokens_entrada_sin_cache": entrada_normal,
        "tokens_salida": salida,
        "tokens_lectura_cache": lectura,
        "tokens_escritura_cache": escritura,
        "tokens_razonamiento_reportados": (
            uso["reasoning_tokens"]
        ),
        "tokens_totales": uso["total_tokens"],
        "solicitudes_exitosas": (
            uso["successful_requests"]
        ),
    }


def calcular_coste(metricas, tarifa):
    """Calcula el coste estimado en USD."""

    limite = tarifa.get("max_tokens_prompt_tarifa")

    if (
        limite is not None
        and metricas["tokens_entrada"] > limite
    ):
        return None

    pares = (
        ("tokens_entrada_sin_cache", "entrada"),
        ("tokens_salida", "salida"),
        ("tokens_lectura_cache", "lectura_cache"),
        (
            "tokens_escritura_cache",
            "escritura_cache_5m",
        ),
    )

    coste = Decimal("0")

    for campo, precio in pares:
        coste += (
            Decimal(metricas[campo])
            * Decimal(str(tarifa[precio]))
        )

    return float(coste / Decimal("1000000"))


def resumir_crewai(resultado, tarifas):
    """Consolida consumo por modelo y por consulta."""

    if resultado.get("metricas_error"):
        raise ValueError(
            "Error recuperando metricas nativas"
        )

    usos = resultado.get("uso_modelos", {})

    if not usos:
        raise ValueError("No hay metricas de modelos")

    detalle = {}

    for modelo, uso in usos.items():
        metricas = normalizar_crewai(uso)

        tarifa = tarifas["modelos"].get(modelo)

        metricas["coste_usd"] = (
            calcular_coste(metricas, tarifa)
            if tarifa is not None
            else None
        )

        detalle[modelo] = metricas

    campos = (
        "tokens_entrada",
        "tokens_entrada_sin_cache",
        "tokens_salida",
        "tokens_lectura_cache",
        "tokens_escritura_cache",
        "tokens_razonamiento_reportados",
        "tokens_totales",
        "solicitudes_exitosas",
    )

    resumen = {
        campo: sum(
            metricas[campo]
            for metricas in detalle.values()
        )
        for campo in campos
    }

    costes = [
        metricas["coste_usd"]
        for metricas in detalle.values()
    ]

    resumen["coste_usd"] = (
        round(sum(costes), 10)
        if all(coste is not None for coste in costes)
        else None
    )

    resumen["latencia_s"] = resultado["latencia_s"]

    resumen["herramientas"] = len(
        resultado["herramientas"]
    )

    resumen["incidencias"] = len(
        resultado["incidencias"]
    )

    resumen["por_modelo"] = detalle

    return resumen
