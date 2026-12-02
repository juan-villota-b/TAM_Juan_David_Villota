# Despliegue

## Estado actual

| | |
| --- | --- |
| Host | `orange-server` · Orange Pi 4A · Debian 12 arm64 |
| Directorio | `/srv/apps/tam-labs/` |
| Contenedores | `tam-labs` (Go, 1.6.5), `tam-rag` (Flask/Gunicorn, 1.5.0) y `tam-db` (PostgreSQL 17 + pgvector) · healthy |
| Datos RAG | PostgreSQL `pgdata/` + PDFs en `data/` |
| Modelos | OpenCode Go `deepseek-v4.1-flash` + `text-embedding-3-small` |
| Ollama local | PC `<pc-tailnet-ip>`, bajo demanda desde la página |
| Escucha | `127.0.0.1:8003` (Go); RAG y PostgreSQL solo en la red interna de Compose |
| Publicación | Caddy, ruta `/tam/*` del sitio del puerto 80 |
| Acceso | LAN y tailnet |

```
http://<lan-ip>/tam/agente
http://<tailnet-ip>/tam/agente
http://<tailnet-host>/tam/agente
http://<local-host>/tam/agente
```

La app funciona sin el PC encendido. El botón **Ollama en tu PC** solo se
habilita si el control del PC responde por Tailscale; al conectar, el RAG de la
Pi enciende Ollama en el PC y lo apaga al cerrar la pestaña, perder el lease o
pulsar Desconectar.

## Topología

```
Caddy :80
  └── /tam/* -> 127.0.0.1:8003 (tam-labs, Go)
                    └── /api/agente/* -> tam-rag:8010 (Flask/Gunicorn)
                                             └── tam-db:5432 (PostgreSQL + pgvector)
```

- **tam-labs** sirve la UI y hace de proxy del agente. Es una imagen `scratch`
  de ~10 MB.
- **tam-rag** extrae PDFs, genera embeddings, trocea, recupera y responde. Corre
  con Gunicorn (`gthread`, 1 worker, 8 hilos) para no usar el servidor de
  desarrollo de Flask.
- **tam-db** guarda sesiones, documentos, chunks y vectores. No publica el
  puerto 5432 al host.

No conviene un solo contenedor: mezclaría el ciclo de vida de Python con el de
PostgreSQL, complicaría el `pg_dump` y perdería el aislamiento. El binario Go
tampoco gana nada dentro del contenedor de Python.

## Requisitos

- Docker Engine 29 + Compose v2 en la Pi.
- Caddy 2 con `admin off`.
- Tailscale en la Pi y en el PC.
- `OPENCODE_API_KEY` para los modelos remotos.
- El PC con Ollama instalado y el control `ollama-control` habilitado.

## Construcción

En el PC:

```bash
cd tam-labs
make arm64              # tam-labs-arm64, incluye UI y assets
docker compose build    # opcional: valida las imágenes en el PC
```

El RAG se construye en la Pi con `rag-service/Dockerfile` (Python 3.12 slim,
`psycopg`, `pgvector` y Gunicorn).

## Instalación

El despliegue copia a `/srv/apps/tam-labs/`:

```text
tam-labs-arm64
compose.yaml
rag-service/        # Dockerfile, pyproject.toml, README.md y src/
rag.env             # 600: key, DSN, token del control y configuración
db.env              # 600: usuario, password y base de PostgreSQL
data/               # PDFs y respaldo del formato JSONL anterior
pgdata/             # volumen de PostgreSQL
backups/            # pg_dump diario
```

```bash
# desde el PC
cd tam-labs && make arm64
tar -czf /tmp/rag-service.tar.gz -C ../rag-service \
    Dockerfile pyproject.toml README.md .dockerignore src
scp tam-labs-arm64 compose.yaml /tmp/rag-service.tar.gz \
    <user>@<tailnet-ip>:/tmp/

# en la placa: respaldo e instalación
ssh <user>@<tailnet-ip>
sudo tar -czf /srv/apps/tam-labs/backups/pre-$(date +%Y%m%d-%H%M).tar.gz \
    -C /srv/apps/tam-labs rag-service compose.yaml rag.env db.env
rm -rf /tmp/rs && mkdir /tmp/rs
tar -xzf /tmp/rag-service.tar.gz -C /tmp/rs
sudo rm -rf /srv/apps/tam-labs/rag-service/src
sudo cp -a /tmp/rs/. /srv/apps/tam-labs/rag-service/
sudo install -m 755 /tmp/tam-labs-arm64 /srv/apps/tam-labs/tam-labs-arm64
sudo cp /tmp/compose.yaml /srv/apps/tam-labs/compose.yaml
cd /srv/apps/tam-labs
sudo docker compose up -d --build
```

`compose.yaml` construye `tam-rag` desde `rag-service/` y `tam-labs` desde el
binario. Los volúmenes `data/` y `pgdata/` no se tocan. El RAG tarda unos 25 s
en precalentar el índice de circuitos después de arrancar (se ve en
`docker logs tam-rag`).

## Migración desde JSONL

La versión anterior guardaba `meta.json`, `chunks.jsonl` y `vectors.npy` por
sesión. La migración se ejecuta una vez, con la base sana y el contenedor
`tam-rag` construido:

```bash
cd /srv/apps/tam-labs
sudo docker compose up -d tam-db
sudo docker compose run --rm --no-deps tam-rag \
    python -m tam_rag.migrate --data-dir /data
sudo docker compose run --rm --no-deps tam-rag \
    python -m tam_rag.describe --data-dir /data
```

`migrate` es idempotente: las sesiones existentes se saltan. Los archivos
viejos quedan en `data/sessions` como respaldo; la aplicación con
`RAG_DATABASE_URL` usa PostgreSQL y no los lee. `describe` genera la descripción
de 3-4 palabras de los documentos migrados; las cargas nuevas la generan solas.

Para pasar una sesión existente al chunking nuevo (por ejemplo, la plantilla de
circuitos) se respalda la base y se ejecuta:

```bash
sudo docker compose run --rm --no-deps tam-rag \
    python -m tam_rag.reindex --session <sesión> --keep-preset
```

La sesión queda temporalmente sin chunks mientras reindexa; los clones
existentes no se tocan. Antes se puede respaldar con `pg_dump` o con
`CREATE TABLE chunks_preset_<id>_backup AS SELECT * FROM chunks WHERE ...`.


## Variables

`rag.env` (modo 600, no versionado):

```text
OPENCODE_API_KEY=...
OPENCODE_BASE_URL=https://opencode.ai/inference/go/openai/v1
RAG_CHAT_PROVIDER=opencode-go
RAG_CHAT_MODEL=deepseek-v4.1-flash
RAG_EMBED_PROVIDER=opencode-go
RAG_EMBED_MODEL=text-embedding-3-small
OLLAMA_URL=http://<pc-tailnet-ip>:11434
RAG_LOCAL_CONTROL_URL=http://<pc-tailnet-ip>:8011
RAG_LOCAL_CONTROL_TOKEN=<token compartido>
RAG_LOCAL_LEASE_SECONDS=180
RAG_DATA_DIR=/data
RAG_DATABASE_URL=postgresql://tam:<password>@tam-db:5432/tam
RAG_MAX_PAGES=650
RAG_SESSION_TTL_HOURS=48
RAG_SESSION_SWEEP_SECONDS=3600
RAG_DOC_ROUTER=1
RAG_EMBED_BATCH=16
RAG_CIRCUITS_SESSION=<sesión plantilla>
RAG_CIRCUITS_EMBEDDING=opencode-go/text-embedding-3-small
```

`db.env` (modo 600, no versionado):

```text
POSTGRES_USER=tam
POSTGRES_PASSWORD=<password>
POSTGRES_DB=tam
```

## Respaldo

`deploy/backup.sh` hace `pg_dump -Fc` y conserva 7 días. Se instala en
`/etc/cron.d/tam-backup`:

```bash
sudo install -m 755 deploy/backup.sh /srv/apps/tam-labs/deploy/backup.sh
sudo install -m 644 deploy/tam-backup.cron /etc/cron.d/tam-backup
```

El respaldo manual es:

```bash
cd /srv/apps/tam-labs
set -a; . ./db.env; set +a
docker exec tam-db pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc \
  > backups/tam-manual-$(date +%Y%m%d-%H%M).dump
```

## Control de Ollama en el PC

El binario `ollama-control` se instala como servicio de sistema en el PC:

```ini
# /etc/systemd/system/ollama-control.service
[Service]
EnvironmentFile=/etc/ollama-control.env
ExecStart=/usr/local/bin/ollama-control
Restart=on-failure
```

`/etc/ollama-control.env` (600) define:

```text
OLLAMA_CONTROL_TOKEN=<token>
OLLAMA_CONTROL_ADDR=<pc-tailnet-ip>:8011
OLLAMA_CONTROL_LEASE=180
```

Ollama escucha en la tailnet:

```ini
# /etc/systemd/system/ollama.service.d/override.conf
[Service]
CPUAffinity=0 2 4 6
Environment="OLLAMA_HOST=<pc-tailnet-ip>:11434"
```

Por defecto Ollama queda apagado y deshabilitado:

```bash
sudo systemctl disable --now ollama
sudo systemctl enable --now ollama-control
```

El control solo inicia/detiene Ollama; no lo arranca al boot. Los endpoints
`/start`, `/heartbeat` y `/stop` exigen `X-Control-Token`; `/status` también.

## Persistencia y sesiones

- PostgreSQL guarda sesiones, documentos, chunks y vectores en `pgdata/`.
- Los PDFs originales quedan en `data/sessions/<sesión>/docs/` para poder
  reindexar sin volver a subirlos.
- Cada navegador guarda su `session_id` en `localStorage`; al recargar vuelve a
  la misma sesión. La página muestra **Sesión de este dispositivo** con el ID
  completo y botón Copiar.
- Varias pestañas del mismo dispositivo comparten la sesión y se sincronizan
  (chat, borrador, PDFs, modelos y Ollama local) mediante eventos `storage`.
- `RAG_SESSION_TTL_HOURS=48` y el hilo `tam-rag-janitor` borran sesiones sin
  actividad. El `updated` se toca en cada carga, estado o chat (máximo una
  escritura cada 30 s). La plantilla de circuitos (`preset: true`) no se borra.
- **Limpiar sesión** llama a `DELETE /session`, borra documentos, chunks,
  vectores y PDFs, limpia el historial y el borrador del navegador, y crea una
  sesión nueva.
- El chat (preguntas y respuestas) queda en el navegador; el servidor guarda los
  documentos, el índice y la descripción de cada PDF.

## Publicación en Caddy

La ruta `/tam/*` ya está dentro del bloque del panel. No crear un sitio nuevo.

```caddyfile
http://<local-host>, http://<tailnet-host>, http://<lan-ip>, http://<tailnet-ip> {
  route {
    redir /tam /tam/ 308
    handle_path /tam/* {
      reverse_proxy 127.0.0.1:8003
    }
    reverse_proxy 127.0.0.1:8002
  }
}
```

## Verificación

```bash
curl -fsS http://<tailnet-ip>/tam/health
curl -fsS http://<tailnet-ip>/tam/api/agente/health
curl -fsS http://<tailnet-ip>/tam/api/agente/preset/circuits
curl -fsS -o /dev/null -w '%{http_code}\n' http://<tailnet-ip>/tam/agente
```

Resultado esperado: versión 1.6.5, `tam-rag` y `tam-db` healthy, catálogo con
`opencode-go` y, si el PC está conectado, `ollama`.

Verificación de la base, fila por fila:

```bash
cd /srv/apps/tam-labs
sudo docker exec tam-db psql -U tam -d tam -c \
  "SELECT count(*), min(vector_dims(embedding)), max(vector_dims(embedding)) FROM chunks;"
sudo docker compose exec tam-rag \
  python -m tam_rag.verify --session <sesión> --pages --reembed
```

El comando anterior revisa todas las filas y muestrea 200 chunks para las
comprobaciones pesadas. Para verificar cada chunk, agregar `--sample 0` (re-extrae
todos los PDFs y consume un núcleo durante varios minutos).

## Rollback

Para volver a la versión anterior se cambia la etiqueta de la imagen en
`compose.yaml` y se recrean los contenedores. Las imágenes quedan en la placa;
`rag.env`, `db.env` y los volúmenes no se tocan.

```bash
cd /srv/apps/tam-labs
# editar compose.yaml: tam-labs:1.4.4 y tam-rag:1.4.2 (por ejemplo)
sudo docker compose up -d
```

La ruta de Caddy no cambia. Para volver a una versión anterior del binario se
restaura su `tam-labs-arm64` y se reconstruye la imagen
(`docker compose build tam-labs`).

## Seguridad

- `tam-labs` corre sin capabilities, rootfs de solo lectura y usuario 65532.
- El RAG y PostgreSQL no publican puertos; solo los alcanza `tam-labs` en la
  red de Compose.
- El control de Ollama escucha solo en la IP de Tailscale y exige token.
- Ollama escucha solo en la IP de Tailscale y está deshabilitado por defecto.
- La app no tiene autenticación propia: el aislamiento es la LAN/tailnet. No
  exponer `/tam/` a internet abierto sin agregar autenticación.
