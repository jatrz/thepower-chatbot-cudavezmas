# Comparativa S14: CUDA Vez Más

Valoración humana definitiva de las seis consultas oficiales. Los equipos multiagente se comparan con el revisor activo. Las líneas compartidas no se atribuyen a un solo framework.

| Métrica | Monoagente | LangGraph | CrewAI |
| --- | ---: | ---: | ---: |
| Líneas efectivas específicas | 77 | 1770 | 1051 |
| Líneas compartidas | — | 1075 | 1075 |
| Tokens medios | 2126,33 | 7814,83 | 7688,33 |
| Coste medio USD | 0,013647 | 0,029714 | 0,015934 |
| Latencia media s | 4,35 | 9,87 | 9,61 |
| Respuestas correctas | 4/6 | 4/6 | 5/6 |
| Facilidad de depuración | 3/5 | 5/5 | 4/5 |

El monoagente obtiene 3/5 porque un solo bucle concentra clasificación, herramientas y respuesta, sin nodos, checkpoints ni trazas por rol. LangGraph obtiene 5/5: el estado, el grafo y la recuperación SQLite por `thread_id` permiten inspeccionar cada paso. CrewAI obtiene 4/5: los roles son claros, pero su orquestación interna es menos visible que el grafo.

Para este caso se elige CrewAI. Frente a LangGraph, su coste medio estimado es un 46,4 % inferior, su latencia un 2,7 % inferior y su código específico un 40,6 % menor. También obtiene una respuesta correcta más en la valoración humana.

Estas diferencias no se atribuyen solo al framework. CrewAI aprovechó caché de prompt y LangGraph registró cero. La tarifa del monoagente es la histórica del enunciado y no está verificada. Cada cifra procede de seis consultas por configuración. Los extras no son equivalentes: hay rechazos del revisor, correcciones y distinto uso de herramientas. El consolidado de LangGraph reúne C01 y C02, anteriores a la corrección de `observacion_duplicada`, con C03–C06 posteriores.
