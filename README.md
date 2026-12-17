# thepower-chatbot-cudavezmas

Aplicación web de atención al cliente para **CUDA Vez Más**, una tienda online. El usuario escribe en el navegador y el asistente responde en español sobre pedidos, envíos, devoluciones, cambios y atención al cliente.

El asistente no consulta compras reales. Si preguntan por un pedido concreto, explica que todavía no hay conexión con la base de datos de pedidos y no inventa números de seguimiento ni estados.

## Objetivo de la actividad

Construir el chatbot por capas, de forma que cada parte tenga una sola responsabilidad:

- la interfaz solo habla con la API;
- la API solo valida la petición HTTP y devuelve JSON;
- el servicio define el comportamiento del asistente;
- la capa LLM es la única que llama a OpenAI;
- la configuración lee las variables de entorno y no muestra la clave.

Así se puede entender el recorrido de un mensaje sin mezclar Flask, la lógica de la tienda y el SDK de OpenAI en el mismo archivo.

## Arquitectura por capas

```text
Usuario → API → Services → LLM → OpenAI
```

```mermaid
flowchart LR
    Usuario[Usuario] --> API[API]
    API --> Services[Services]
    Services --> LLM[LLM]
    LLM --> OpenAI[OpenAI]
```

1. El usuario escribe en `templates/index.html` y el navegador envía `POST /api/chat`.
2. `api/routes.py` comprueba que el JSON incluye un `message` no vacío.
3. `services/chatbot_service.py` añade las instrucciones de atención al cliente.
4. `llm/openai_client.py` llama a la API Responses de OpenAI con la clave y el modelo de `config/settings.py`.
5. El texto generado vuelve por el mismo camino hasta el navegador.

La interfaz y el servicio no usan el SDK de OpenAI. La clave no se escribe en el código ni en el HTML.

## Carpetas

| Carpeta | Para qué sirve |
| --- | --- |
| `api/` | Rutas HTTP. Expone `POST /api/chat` y devuelve la respuesta o un error con su código HTTP. |
| `services/` | Lógica del asistente: tono, idioma y reglas sobre pedidos, envíos, devoluciones y cambios. |
| `llm/` | Cliente de OpenAI. Envía el mensaje y devuelve el texto generado. |
| `config/` | Carga `.env` con `python-dotenv` y publica `OPENAI_API_KEY` y `OPENAI_MODEL`. |
| `templates/` | Página del chat. Muestra los mensajes del usuario y del asistente. |

`app.py`, en la raíz, crea la aplicación Flask, registra el blueprint y sirve `/`.

## Requisitos previos

- WSL con Ubuntu. Abre la terminal Ubuntu, no PowerShell.
- Python 3, `venv` y `pip`. Si faltan:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip
```

- Conexión a internet para instalar dependencias y llamar a OpenAI.
- Una clave de API de OpenAI. No la compartas ni la subas a Git.

El entorno virtual de Windows no sirve en Ubuntu. Si ya existe una carpeta `.venv` creada fuera de WSL, bórrala antes de continuar.

## Instalación de dependencias

Sitúate en la carpeta del proyecto `thepower-chatbot-cudavezmas` dentro de Ubuntu y crea el entorno virtual de Linux:

```bash
cd thepower-chatbot-cudavezmas
```

Instala las dependencias:

```bash
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

El archivo `requirements.txt` instala Flask, el SDK oficial `openai` y `python-dotenv`. El prompt debe mostrar `(.venv)` antes de seguir.

## Configuración del archivo .env

Copia la plantilla y edítala. No subas el `.env` a Git: ya está ignorado.

```bash
cp .env.example .env
nano .env
```

Contenido:

```text
OPENAI_API_KEY=pon_aqui_tu_api_key
OPENAI_MODEL=gpt-6-luna
```

Sustituye `pon_aqui_tu_api_key` por tu clave real. Guarda con `Ctrl+O` y cierra nano con `Ctrl+X`. Si omites `OPENAI_MODEL`, la aplicación usa `gpt-6-luna`. Si falta `OPENAI_API_KEY`, el arranque o la petición fallan con un mensaje claro y sin mostrar la clave.

## Cómo ejecutar la aplicación

Con el entorno activado y el `.env` creado:

```bash
source .venv/bin/activate
python app.py
```

Abre [http://127.0.0.1:5000](http://127.0.0.1:5000) en el navegador de Windows. WSL redirige ese puerto. La aplicación escucha en el puerto 5000. Para pararla, pulsa `Ctrl+C` en la misma terminal de Ubuntu.

## Cómo probar el chatbot

En la página, escribe:

```text
¿Dónde está mi pedido?
```

Pulsa **Enviar** o Enter. La interfaz llama a `POST /api/chat` con este JSON:

```json
{"message": "¿Dónde está mi pedido?"}
```

La respuesta esperada debe decir, con un tono amable, que todavía no puede consultar ese pedido. No debe inventar un número de seguimiento ni un estado.

También puedes probar la API desde otra terminal de Ubuntu mientras `app.py` sigue en marcha:

```bash
curl -s -X POST http://127.0.0.1:5000/api/chat \
  -H "Content-Type: application/json; charset=utf-8" \
  -d '{"message":"¿Dónde está mi pedido?"}'
```

## Base de datos de pedidos

Todavía no existe conexión con una base de datos real de pedidos. El asistente solo puede responder de forma general. Ante una consulta concreta, como un número de pedido o un seguimiento, debe explicar esa limitación en lugar de simular que ha consultado la compra.

## Práctica S14: equipos multiagente

Esta sección no sustituye al chatbot web anterior. La práctica S14 compara un monoagente original con dos equipos que atienden las mismas seis consultas de CUDA Vez Más: uno con LangGraph y otro con CrewAI.

### Objetivo y arquitectura

El monoagente resuelve cada consulta en un único bucle con herramientas. LangGraph separa la clasificación, la atención especializada, las herramientas y, si se activa, la revisión y una corrección. CrewAI reparte el mismo trabajo entre agentes y tareas. La tienda, los prompts, la revisión, la seguridad, la configuración y la observabilidad están en `multiagent/` y no se atribuyen a un solo framework. La persistencia SQLite es específica de LangGraph.

### Modelos, agentes y herramientas

Por defecto, el clasificador y el revisor usan `claude-haiku-5-5`. El especialista usa `claude-opus-5-5`. El monoagente original usa `claude-opus-5-5`. Cada equipo puede consultar un pedido, buscar en las preguntas frecuentes y abrir una incidencia. El revisor es opcional y puede pedir como máximo una corrección. Las herramientas no consultan compras reales: dependen de los datos incluidos en el archivo original del profesor.

### Python e instalación

Hace falta Python 3.12.16. Desde la raíz del repositorio, en la terminal de WSL, crea el entorno con ese intérprete. Si `python3` ya es 3.12.16, puedes usarlo directamente:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -c 'import sys; assert sys.version.startswith("3.12.16"), sys.version'
python -m pip install -r requirements-s14.txt
```

Si `python3` tiene otra versión, sustituye el primer comando por el ejecutable 3.12.16 del sistema, por ejemplo `python3.12 -m venv .venv`. Las dependencias directas quedan fijadas en `requirements-s14.txt`. No hace falta instalar paquetes adicionales para ejecutar la práctica.

### Configuración segura

No escribas claves en el código ni las subas al repositorio. Los equipos leen por defecto `$HOME/.config/thepower-cudavezmas/.env.s14`. Puedes indicar otro archivo con `CUDA_ENV_FILE`.

Variables necesarias y opcionales, sin valores reales:

```text
ANTHROPIC_API_KEY
ANTHROPIC_CLASSIFIER_MODEL
ANTHROPIC_SPECIALIST_MODEL
ANTHROPIC_REVIEWER_MODEL
LANGFUSE_ENABLED
LANGFUSE_PUBLIC_KEY
LANGFUSE_SECRET_KEY
LANGFUSE_HOST
CUDA_ENV_FILE
CUDA_ORIGINAL_FILE
```

Si omites los modelos, se usan los valores por defecto. `LANGFUSE_ENABLED` queda desactivado salvo que valga `true`, `1` o `yes`. El archivo `.env.example` de la raíz solo corresponde al chatbot web y no configura esta práctica.

### Ejecución

Desde la raíz, con el entorno activado:

```bash
python equipo_langgraph.py --json "Hola, ¿dónde está mi pedido 1234?"
python equipo_crewai.py --json "Hola, ¿dónde está mi pedido 1234?"
```

Para activar el revisor:

```bash
python equipo_langgraph.py --revisor --json "Hola, ¿dónde está mi pedido 1234?"
python equipo_crewai.py --revisor --json "Hola, ¿dónde está mi pedido 1234?"
```

La consulta es opcional. Si no se indica, ambos programas usan la consulta del pedido 1234.

### Persistencia y recuperación

Solo LangGraph guarda checkpoints. `--thread-id` y `--db` exigen `--persistir`. La recuperación no admite opciones de ejecución y no vuelve a llamar a los modelos:

```bash
python equipo_langgraph.py --persistir --thread-id s14-ejemplo --db checkpoints/ejemplo.sqlite --json "Hola, ¿dónde está mi pedido 1234?"
python equipo_langgraph.py --recuperar s14-ejemplo --db checkpoints/ejemplo.sqlite
```

Las demostraciones ya conservadas usan `checkpoints/s14_demostracion.sqlite` con el hilo `s14-demo-C02` y `checkpoints/s14_demostracion_v2.sqlite` con `s14-demo-C02-v2`. Esas bases están excluidas del repositorio. Solo deben abrirse archivos SQLite de confianza.

### Langfuse

La observabilidad es opcional. Para intentar una exportación remota, activa `LANGFUSE_ENABLED` y define la clave pública, la clave secreta y el host. No definas `OTEL_SDK_DISABLED=true` si quieres exportar. `CREWAI_DISABLE_TELEMETRY=true` desactiva la telemetría propia de CrewAI, no la integración de la práctica. La recepción remota de ambos frameworks fue confirmada visualmente, pero los JSON de ejecución conservan `exportacion_confirmada` en false y la integridad completa de todas las observaciones no se verificó automáticamente.

### Reintentos y errores

Cada cliente espera como máximo 90 segundos y admite un reintento. Los errores de proveedor se clasifican como tiempo de espera, conexión, configuración, permanente, transitorio o desconocido, sin mostrar detalles internos. Si el flujo no puede completarse con garantías, la respuesta segura no inventa operaciones. Un rechazo del revisor se conserva como error funcional y no se convierte en una respuesta correcta.

### Pruebas offline

Para ejecutar la suite sin conexiones externas:

```bash
export OTEL_SDK_DISABLED=true
export CREWAI_DISABLE_TELEMETRY=true
export LANGFUSE_ENABLED=false
unset ANTHROPIC_API_KEY CUDA_ENV_FILE
unset LANGFUSE_PUBLIC_KEY LANGFUSE_SECRET_KEY LANGFUSE_HOST
python -m pytest -q --tb=short --disable-warnings tests/
```

La regresión final registrada es de 476 pruebas superadas, 1277 warnings, cero fallos y 46,79 segundos. Este cierre documental no vuelve a ejecutarla.

### Evidencias y comparativa

La comparativa definitiva está en [comparativa.md](comparativa.md). El cierre aprobado está en [evidencias/s14/cierre/resumen_final.json](evidencias/s14/cierre/resumen_final.json). Las mediciones originales permanecen en:

- `evidencias/s14/baseline/resultados.json`
- `evidencias/s14/langgraph/desarrollo/resultados.json`
- `evidencias/s14/langgraph/final/resultados_consolidados.json`
- `evidencias/s14/crewai/desarrollo/resultados.json`
- `evidencias/s14/crewai/final/resultados.json`

Los scripts `scripts/evaluar_monoagente.py`, `scripts/evaluar_langgraph.py` y `scripts/evaluar_crewai.py` rechazan sobrescribir una evidencia existente. No repitas las consultas ya evaluadas.

### Archivo original del profesor

`multiagent/tienda.py` carga `referencias/s14/agente_cuda.py`. Esa carpeta está ignorada por Git, así que el archivo debe colocarse manualmente en esa ruta antes de ejecutar los equipos. Si se guarda en otro lugar, indica su ruta con `CUDA_ORIGINAL_FILE`.

### Limitaciones

La comparación usa seis consultas por configuración. La caché benefició a CrewAI y no apareció en LangGraph, así que el coste no mide solo el framework. La tarifa histórica del monoagente procede del enunciado y no está verificada. LangGraph y CrewAI registraron rechazos del revisor. El resultado consolidado de LangGraph combina consultas anteriores y posteriores a la corrección de una observación duplicada. La valoración humana aprobada es 4/6 para el monoagente, 4/6 para LangGraph y 5/6 para CrewAI. La elección definitiva para este caso es CrewAI.
