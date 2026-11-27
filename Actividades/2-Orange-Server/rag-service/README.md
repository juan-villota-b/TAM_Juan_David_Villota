# tam-rag

Servicio RAG del agente de TAM Labs. Indexa varios PDFs por sesión, recupera
fragmentos con embeddings y responde citando documento y página.

En producción corre en la Orange Pi, en el contenedor `tam-rag`, y el binario Go
de `tam-labs` le reenvía `/api/agente/*` bajo el mismo origen. El navegador nunca
habla con este puerto de forma directa. En el PC se corre igual para desarrollo.

Modelos por defecto:

- Chat: `deepseek-v4.1-flash` de OpenCode Go, con `reasoning_effort: low`.
- Embeddings: `text-embedding-3-small` de OpenCode Go.
- Ollama local: opcional, bajo demanda desde la página y solo si el PC está en
  la tailnet.

## Requisitos

- Python 3.12 y `uv`.
- Una API key de OpenCode Go para el chat y los embeddings remotos.
- PostgreSQL 17 con la extensión `pgvector` (contenedor `tam-db`).
- Ollama solo si se quieren usar modelos locales; el PC ejecuta
  `qwen3-embedding:0.6b` y `qwen3:0.6b` como fallback.

## Almacenamiento

Los metadatos, los documentos, los fragmentos y los vectores viven en
PostgreSQL 17 con `pgvector`. Los PDFs originales quedan en el volumen
`/data/sessions/<sesión>/docs/`; la base de datos guarda la fila de cada
fragmento con su `text`, `page`, `page_end`, `section`, `embed_text` y el vector
de 1536 dimensiones de `text-embedding-3-small`.

| Dato | Dónde | Por qué |
| --- | --- | --- |
| Sesiones, documentos, chunks y vectores | PostgreSQL `tam-db` | Transacciones, consultas SQL y verificación por fila |
| PDFs originales | Volumen `data/` | Se pueden reindexar sin volver a subirlos |
| Selección de modelos | `data/models.json` | Configuración global pequeña |
| Índices BM25 y vocabulario | Memoria del proceso | Se reconstruyen al arrancar y se comparten entre clones |

El esquema está en `store.py` (`SCHEMA`). Las tablas son `sessions`,
`documents` y `chunks`; `chunks.seq` conserva el orden de inserción y
`chunks.embedding` es un `vector` de pgvector. Un `DELETE` de sesión borra en
cascada documentos y chunks, y después el directorio de PDFs.

La migración desde el formato anterior (`meta.json`, `chunks.jsonl`,
`vectors.npy`) se hace una vez:

```bash
python -m tam_rag.migrate --data-dir /data
python -m tam_rag.describe --data-dir /data
```

`migrate` es idempotente y no borra los archivos viejos. `describe` genera la
descripción de 3-4 palabras de los documentos migrados; las cargas nuevas la
generan durante la indexación.

## Ciclo de vida de la sesión

Cada navegador guarda su `session_id` en `localStorage`. El servidor toca
`updated` en cada carga, consulta de estado o chat (como máximo una escritura
cada 30 s) y un hilo `tam-rag-janitor` borra las sesiones sin actividad después
de `RAG_SESSION_TTL_HOURS` (48 h por defecto). La plantilla de circuitos tiene
`preset: true` y nunca se borra.

El botón **Limpiar sesión** de la página llama a `DELETE /session`: cancela la
indexación, borra documentos, chunks, vectores y PDFs, limpia el historial y el
borrador del navegador, y crea una sesión nueva. No queda nada de la sesión
anterior en el servidor.

## Descripciones y router

Al terminar de trocear un PDF, el modelo de chat genera una descripción de 3 o
4 palabras (`descriptions.py`). La descripción se guarda en `documents`, se
muestra en la lista de PDFs y se incluye en el catálogo del prompt.

En el chat normal, `deepseek-v4.1-flash` recibe el catálogo `id: nombre —
descripción` y elige hasta 4 documentos relevantes. Es un router **suave**: los
documentos elegidos reciben un pequeño boost en la búsqueda densa, pero nunca
ocultan el resto del corpus. Si el router falla, tarda o no devuelve ids
válidos, la recuperación híbrida sigue funcionando sobre todos los documentos.
El modo `overview` no usa router: muestrea fragmentos de cada PDF y el catálogo
completo para que el modelo pueda describir o comparar todos los documentos.

## Verificación

```bash
# Integridad de todas las filas + muestra de 200 chunks (rápido)
python -m tam_rag.verify --session <id> --pages --reembed

# Verificación completa de todos los chunks (pesada: re-extrae todos los PDFs)
python -m tam_rag.verify --session <id> --pages --reembed --sample 0
```

`--pages` vuelve a extraer las páginas tocadas por los chunks muestreados y
comprueba que el texto está en la página declarada. `--reembed` vuelve a llamar
al modelo de embeddings y compara el coseno contra el vector guardado; un valor
menor que 0.99 se reporta como error. `--sample 200` es el valor por defecto para
no quemar un núcleo durante minutos con corpus de miles de páginas; `--sample 0`
hace la verificación completa.

```bash
uv sync --group dev
cp .env.example .env
# completar OPENCODE_API_KEY
chmod 600 .env
set -a; . ./.env; set +a
uv run tam-rag --check
uv run pytest          # 49 tests, sin red
```

`--check` verifica el catálogo de OpenCode Go y, si está configurado, el Ollama
local.

## Correr

```bash
set -a; . ./.env; set +a
uv run tam-rag                          # 127.0.0.1:8010
uv run tam-rag --host 0.0.0.0           # dentro del contenedor
```

En la placa se usa `docker compose up -d` con la imagen `tam-rag`. El archivo
`deploy/tam-rag.service` queda como alternativa de systemd de usuario.

## Despliegue en la placa

El servicio vive en `/srv/apps/tam-labs/` junto a `tam-labs`:

```text
/srv/apps/tam-labs/
├── compose.yaml
├── db.env             # 600: usuario, password y base de PostgreSQL
├── pgdata/            # volumen de PostgreSQL (no versionar)
├── rag.env            # 600: API key, DSN, token del control y configuración
├── rag-service/       # Dockerfile, pyproject.toml y src/
├── tam-labs-arm64
├── backups/           # pg_dump y respaldos del despliegue
└── data/              # volumen: PDFs y respaldo del formato JSONL anterior
```

`rag.env` (no versionado) define, entre otras cosas:

```text
RAG_CHAT_PROVIDER=opencode-go
RAG_CHAT_MODEL=deepseek-v4.1-flash
RAG_EMBED_PROVIDER=opencode-go
RAG_EMBED_MODEL=text-embedding-3-small
RAG_DATA_DIR=/data
RAG_DATABASE_URL=postgresql://tam:<password>@tam-db:5432/tam
RAG_MAX_PAGES=650
RAG_SESSION_TTL_HOURS=48
RAG_SESSION_SWEEP_SECONDS=3600
RAG_DOC_ROUTER=1
RAG_EMBED_BATCH=16
RAG_CIRCUITS_SESSION=<sesión plantilla>
RAG_CIRCUITS_EMBEDDING=opencode-go/text-embedding-3-small
RAG_LOCAL_CONTROL_URL=http://<pc>:8011
RAG_LOCAL_CONTROL_TOKEN=<token compartido>
```

`db.env` (no versionado, modo 600) define `POSTGRES_USER`, `POSTGRES_PASSWORD` y
`POSTGRES_DB`. PostgreSQL no publica el puerto 5432 al host: solo lo ven los
contenedores de la red `tamnet`.

## Por qué no un solo contenedor

La aplicación y la base van en contenedores separados. Meter PostgreSQL dentro
de `tam-rag` reduciría el aislamiento, obligaría a reiniciar la base con cada
cambio de Python, haría más difícil el `pg_dump` y mezclaría dos ciclos de vida
(índice y datos). El binario Go (`tam-labs`) también queda aparte porque es una
imagen `scratch` de ~10 MB; unirlo al contenedor de Python lo haría crecer sin
beneficio. Tres contenedores con una red interna y dos volúmenes es la topología
correcta para este servidor de 4 GB.

## Configuración

| Variable | Default | Uso |
| --- | --- | --- |
| `OPENCODE_API_KEY` | — | Key de OpenCode Go (solo en `.env`/`rag.env`). |
| `OPENCODE_BASE_URL` | `https://opencode.ai/inference/go/openai/v1` | Endpoint OpenAI-compatible. |
| `RAG_CHAT_PROVIDER` | `opencode-go` | `opencode-go` u `ollama`. |
| `RAG_CHAT_MODEL` | `deepseek-v4.1-flash` | Modelo de chat remoto; `qwen3:0.6b` con Ollama. |
| `RAG_EMBED_PROVIDER` | `opencode-go` | `opencode-go` u `ollama`. |
| `RAG_EMBED_MODEL` | `text-embedding-3-small` | Embeddings remotos; `qwen3-embedding:0.6b` local. |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama del PC (opcional). |
| `RAG_LOCAL_CONTROL_URL` | — | Control de Ollama del PC. |
| `RAG_LOCAL_CONTROL_TOKEN` | — | Token compartido con el control. |
| `RAG_LOCAL_LEASE_SECONDS` | `180` | Gracia sin latido antes de apagar Ollama. |
| `RAG_DATA_DIR` | `data` | Sesiones, PDFs, fragmentos y vectores. |
| `RAG_DATABASE_URL` | — | DSN de PostgreSQL; si falta, se usa el backend JSONL. |
| `RAG_SESSION_TTL_HOURS` | `48` | Vencimiento de sesiones sin actividad. |
| `RAG_SESSION_SWEEP_SECONDS` | `3600` | Frecuencia del hilo que borra sesiones vencidas. |
| `RAG_DOC_ROUTER` | `1` | Activa el router suave por descripciones. |
| `RAG_CIRCUITS_SESSION` | — | Sesión plantilla de la biblioteca de circuitos. |
| `RAG_CIRCUITS_EMBEDDING` | `opencode-go/text-embedding-3-small` | Embedding que exige la biblioteca. |
| `RAG_MIN_SCORE` | `0.25` | Similitud mínima para un fragmento. |
| `RAG_HISTORY_MIN_SCORE` | `0.45` | Similitud mínima para reutilizar un turno. |
| `RAG_TOP_K` | `6` | Fragmentos por pregunta. |
| `RAG_NUM_CTX` | `8192` | Contexto para el modelo local de Ollama. |
| `RAG_NUM_PREDICT` | `2048` | Tokens de salida; el cliente remoto usa 4096 como mínimo porque el razonamiento consume presupuesto. |
| `RAG_CHUNK_SIZE` | `1000` | Tamaño objetivo del fragmento. |
| `RAG_CHUNK_OVERLAP` | `150` | Solape por oraciones. |
| `RAG_EMBED_BATCH` | `16` | Fragmentos por llamada de embeddings. |
| `RAG_MAX_PDF_MB` | `25` | Tamaño máximo por PDF. |
| `RAG_MAX_DOCS` | `10` | PDFs por sesión. |
| `RAG_MAX_PAGES` | `400` (650 en la placa) | Páginas por PDF. |

## API

| Método | Ruta | Uso |
| --- | --- | --- |
| `GET` | `/health` | Estado de embeddings, generación y modelos. |
| `GET` | `/live` | Liveness barata para el healthcheck de Docker. |
| `GET` | `/models` | Catálogo de chat y embeddings y selección actual. |
| `POST` | `/models` | Cambia `chat` y/o `embedding`. Un cambio de embedding reindexa. |
| `POST` | `/reindex` | Resetea y reindexa todas las sesiones (la plantilla no). |
| `GET` | `/preset/circuits` | Estado de la biblioteca (listo, embedding, documentos). |
| `POST` | `/preset/circuits` | Clona la biblioteca en una sesión nueva. |
| `GET` | `/local/status` | Estado del Ollama local y del control del PC. |
| `POST` | `/local/enable` | Enciende Ollama en el PC (`{"confirm": true}`). |
| `POST` | `/local/heartbeat` | Renueva el lease de la sesión local. |
| `POST` | `/local/disable` | Apaga Ollama y vuelve a los modelos remotos. |
| `POST` | `/session` | Crea una sesión de navegador. |
| `DELETE` | `/session?session_id=...` | Borra la sesión, sus PDFs, chunks y vectores. |
| `GET` | `/stats?session_id=...` | Conteos, dimensión, textos vacíos y páginas inválidas. |
| `POST` | `/upload` | Sube PDFs (`files`, `session_id`). |
| `GET` | `/status?session_id=...` | Estado de cada documento, descripción y fragmentos listos. |
| `DELETE` | `/docs/<id>?session_id=...` | Quita un documento y cancela su indexación. |
| `POST` | `/chat` | Pregunta (`session_id`, `message`, `history`, `mode`); NDJSON en streaming. |

Eventos del chat: `sources` (documento, página, fragmento), `delta` (texto),
`refusal` (sin documentos o sin sustento), `error` y `done` (con métricas).

## Biblioteca de circuitos

La sesión plantilla contiene los cinco volúmenes de Kuphaldt (DC, AC,
semiconductores, digital y referencia): 2 354 páginas y 5 471 fragmentos. Se
marca `preset: true` para que el TTL no la borre y se configura en
`RAG_CIRCUITS_SESSION`.

`POST /preset/circuits` copia la plantilla en una sesión nueva
(`Store.clone_session`) sin reindexar y devuelve el `session_id`; la página
guarda la sesión anterior y muestra **Volver**. El clon exige el mismo embedding
que la plantilla (`text-embedding-3-small`); si no coincide, responde 409.

## Cambio de modelos y latencia

El catálogo agrupa los modelos remotos y los locales (si Ollama está encendido).
La selección es global, se guarda en `data/models.json` y la página la conserva
en caché. Un cambio de chat no reindexa; un cambio de embedding resetea el índice
y reindexa las sesiones en segundo plano.

Los índices léxicos (BM25, vocabulario y frases) se construyen una vez por
corpus:

- el stemmer memoiza cada token distinto, así que 5 471 fragmentos tardan
  segundos y no minutos;
- la caché se comparte entre la plantilla y sus clones por firma de contenido
  (cantidad y extremos de los fragmentos), no por `session_id`;
- al arrancar se precalcula la plantilla en un hilo (`Pipeline.warm`); en la
  placa tarda unos 25 s y el log muestra `tam-rag warm <sesión>: <tiempo>`.

El proxy de Go espera hasta 300 s los encabezados; una pregunta típica de la
biblioteca responde en unos 6 s con `deepseek-v4.1-flash`.

## Modelos locales bajo demanda

La placa no ejecuta Ollama. Si el PC está encendido y en la tailnet, la página
puede pedir `POST /local/enable`; el RAG llama al control del PC, que ejecuta
`systemctl start ollama`. Mientras la pestaña está abierta envía un latido cada
30 s; al cerrar la pestaña (`sendBeacon`), pulsar Desconectar, perder el latido o
vencer el lease, el control ejecuta `systemctl stop ollama`. El servicio
`ollama.service` queda `disabled` y `stopped` por defecto.

El control del PC es un binario Go pequeño (`../ollama-control/`) con token
compartido, escuchando solo en la IP de Tailscale. La selección de modelos
locales se rechaza si el control está apagado y el catálogo no los muestra.

## Cómo funciona

1. Cada PDF se extrae página por página con `pypdf`. Se detectan por frecuencia
   los encabezados y pies repetidos (normalizando los números de página) y se
   eliminan antes de trocear. Es genérico: funciona con cualquier PDF, no solo
   con el RETIE.
2. El texto se corta por párrafos y oraciones, con solape de oraciones completas
   (1000/150) y fusión de continuaciones entre páginas. Cada fragmento guarda
   `page`, `page_end`, `section` y un `embed_text` con documento, descripción y
   página. El tope de fusión es 1400 caracteres para no producir fragmentos
   gigantes.
3. Al terminar el troceado, el chat genera una descripción de 3 o 4 palabras.
   El chat normal la usa en un router suave: los documentos elegidos reciben un
   boost, pero la recuperación sigue cubriendo todo el corpus. El modo
   `overview` incluye el catálogo completo y muestrea cada PDF.
4. Recuperación híbrida: coseno denso + BM25, con prioridad densa para
   paráfrasis y prioridad léxica cuando la pregunta trae códigos exactos
   (`NTC 2050`, `690.13`, `Título 13`). Los índices con puntos suspensivos se
   penalizan. En conversaciones, los turnos previos se seleccionan por embedding
   (hasta 4 de los últimos 24) y se consultan por separado.
5. Los aciertos principales se completan con el fragmento anterior/siguiente de
   la misma página, para que una lista partida llegue completa. La vista de
   fuentes muestra el fragmento entero.
6. Si no hay fragmentos por encima del umbral, o el modelo no produce texto, la
   respuesta es «No encontré información suficiente en los documentos
   cargados.».
7. El prompt pide Markdown básico y fórmulas en LaTeX; con el modelo remoto la
   respuesta conserva el LaTeX y la página lo renderiza con KaTeX. El modelo
   local pequeño se convierte a texto plano porque su LaTeX no es fiable.

Con embeddings locales, los PDFs y los vectores quedan en el PC. Con embeddings
remotos, los fragmentos también se envían a OpenCode Go para generar los
vectores. Al generar, se envían los fragmentos recuperados; no se envía el PDF
completo.

## Estructura

```text
src/tam_rag/
├── app.py             Flask, sesiones, carga, estado, stats, chat y preset
├── bm25.py            BM25 para la recuperación híbrida
├── config.py          Variables de entorno
├── describe.py        CLI para descripciones de documentos migrados
├── descriptions.py    Descripción de 3-4 palabras y catálogo
├── ingest.py          Indexación en segundo plano
├── local_models.py    Control de Ollama bajo demanda
├── messages.py        Textos de error y avisos
├── migrate.py         Migración JSONL/.npy -> PostgreSQL
├── models.py          Selección y catálogo de modelos
├── ollama_client.py   Cliente de Ollama
├── opencode_client.py Cliente OpenAI-compatible de OpenCode Go
├── pipeline.py        Recuperación, router, citas, cachés y respuesta
├── reindex.py         Reindexa una sesión completa (plantilla incluida)
├── store.py           Store JSONL y PgStore (PostgreSQL + pgvector)
├── text.py            Extracción, chunking y stemmer memoizado
└── verify.py          Verificación de chunks, páginas y vectores
```

## Reindexar una sesión

Para pasar una sesión existente al chunking/descripciones actuales sin tocar los
PDFs:

```bash
python -m tam_rag.reindex --session <id> --keep-preset
```

El comando marca la sesión como no-preset durante el trabajo, borra sus chunks,
reindexa todos sus documentos y vuelve a marcarla como preset al terminar. La
biblioteca de circuitos queda temporalmente sin chunks mientras corre; los
clones existentes no se tocan. Antes de una reindexación grande se respalda la
base (`pg_dump`) o las tablas `chunks_preset_<id>_backup` /
`documents_preset_<id>_backup`.

## Pruebas

```bash
uv run pytest
```

Las pruebas de API, chunking, pipeline y store no requieren red. Las de
PostgreSQL se activan con una base descartable:

```bash
RAG_TEST_DATABASE_URL=postgresql://tam:tam@127.0.0.1:55432/tam \
  uv run pytest tests/test_pg_store.py
```

Las pruebas usan embeddings y LLM falsos; no requieren Ollama ni la API key.
