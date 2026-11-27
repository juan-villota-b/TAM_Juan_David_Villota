# Orange Server

Trabajo de infraestructura y port del proyecto de MNIST de TAM a la Orange Pi 4A
(`orange-server`, Debian 12 arm64, 4 GB de RAM, 8 núcleos Cortex-A55).

El servicio original de `../1-Mnist` usaba Flask y TensorFlow 2.21 para dos
modelos de menos de 400 000 parámetros. Acá está reescrito como un único binario
de Go, con los pesos embebidos, corriendo en Docker detrás de Caddy y accesible
por la tailnet de Tailscale. Además se agregó un banco de pruebas de series de
tiempo con cuatro arquitecturas (DNN, RNN, LSTM y GRU), un modelo armónico de
cuatro parámetros, modo directo y recursivo con curva de error, una serie
sintética con coseno y ruido ajustables, y ventanas móviles.

Sobre esa base se agregó un agente RAG: carga de PDFs por sesión, recuperación
híbrida, respuestas con documento y página, una biblioteca de circuitos ya
indexada y modelos remotos de OpenCode Go con Ollama local opcional.

## Qué hay en esta carpeta

| Ruta | Contenido |
| --- | --- |
| `tam-labs/` | **El port completo.** Código Go, pesos, series, interfaz, scripts de entrenamiento, Dockerfile, compose y README técnico. |
| `rag-service/` | Servicio RAG del agente: Flask/Gunicorn, `pypdf`, BM25, PostgreSQL + pgvector y embeddings. Corre en la placa en el contenedor `tam-rag`; el binario Go le reenvía `/api/agente/*`. |
| `ollama-control/` | Control del Ollama del PC bajo demanda: binario Go, token, lease y `systemctl start/stop`. |
| `docs/` | Arquitectura, validación contra TensorFlow, despliegue y capturas del servicio funcionando. |
| `anexos/panel-servidor/` | Código del panel de monitoreo del servidor. Es el contexto donde corre el port, no forma parte de la actividad de TAM. |

## El servicio

| Vista | Qué hace |
| --- | --- |
| `/tam/` | Portada: qué corre, cuánto pesa y enlaces a los laboratorios. |
| `/tam/digitos` | Se dibuja o se sube un dígito; la red densa y la convolucional responden en paralelo, con los 32 filtros y los 32 mapas de activación de la primera convolución. |
| `/tam/series` | Dos series reales y una sintética con coseno ajustable; DNN, RNN, LSTM, GRU y un modelo armónico de 4 parámetros compiten en cada origen, con modo directo y recursivo (curva de error), ventana arrastrable, banda del 80 % y validación con origen móvil. |
| `/tam/modelos` | Inventario técnico: parámetros, precisión, latencia real medida en la placa, memoria residente y tamaño del binario. |
| `/tam/agente` | Agente RAG: varios PDFs por sesión, biblioteca de circuitos preindexada, chat con fuentes, Markdown y fórmulas. Ollama local opcional y bajo demanda. |

## Dónde corre

```
http://<tailnet-ip>/tam/                    Tailscale, desde cualquier lugar
http://<tailnet-host>/tam/  Tailscale, con MagicDNS
http://<lan-ip>/tam/                    LAN (la IP cambia con la red)
```

El panel de monitoreo del servidor sigue en la raíz del mismo sitio
(`http://<lan-ip>/` en la LAN actual); la ruta `/tam/*` se agregó dentro del
mismo Caddy, sin abrir puertos nuevos. El acceso es privado: LAN y tailnet, no
internet abierto.

## El agente RAG

La vista `/tam/agente` es un banco de trabajo con dos pestañas:

- **Documentos**: biblioteca de circuitos, carga de hasta 10 PDFs (25 MB y 400
  páginas por archivo), estado de indexación por documento y lista de PDFs.
- **Modelos**: chat, embeddings y el botón de Ollama local.

Cada dispositivo guarda su `session_id` en `localStorage` y las pestañas del
mismo navegador se sincronizan (borrador, historial, limpieza, PDFs, modelos y
Ollama). Los metadatos, chunks y vectores quedan en PostgreSQL 17 + pgvector
(`pgdata/`); los PDFs originales, en `data/`; el TTL de 48 h borra las sesiones
sin actividad y la plantilla de circuitos está protegida con `preset: true`.
**Limpiar sesión** borra también los documentos y vectores del servidor y abre
una sesión nueva.

La biblioteca de circuitos son los cinco volúmenes de Kuphaldt (DC, AC,
semiconductores, digital y referencia): 2 354 páginas y 5 471 fragmentos
reindexados con el chunker nuevo. El botón la clona en menos de un segundo, sin
reindexar, y deja el botón **Volver** para regresar a la sesión del dispositivo.

Por defecto usa OpenCode Go: chat `deepseek-v4.1-flash` con esfuerzo de
razonamiento bajo y embeddings `text-embedding-3-small`. Funciona sin el PC
encendido. El índice léxico (BM25, vocabulario y frases) se precalcula al
arrancar para la biblioteca (unos 25 s en la placa) y se comparte entre la
plantilla y sus clones; una pregunta típica responde en segundos, no minutos. El
proxy espera hasta 300 s los encabezados del RAG.

Las respuestas se muestran en una tarjeta con el texto, las métricas y las
fuentes (documento y página). El texto admite Markdown básico y las fórmulas se
renderizan con KaTeX self-hosted, sin depender de internet.

Si el PC está en la tailnet, el botón **Ollama en tu PC** pide confirmación,
enciende Ollama bajo demanda y lo apaga al cerrar la pestaña, al perder el lease
o al pulsar Desconectar. El control es un binario Go pequeño en el PC, con token
y `systemctl start/stop`; `ollama.service` queda `disabled` y `stopped` por
defecto. El agente responde con el contenido de los PDFs; si la recuperación no
alcanza, dice que no encontró información suficiente. No impone una restricción
de dominio.

Detalle en [`rag-service/README.md`](rag-service/README.md).

## Números

| | |
| --- | --- |
| Precisión en las 10 000 imágenes de prueba | **97,13 %** densa · **98,70 %** convolucional |
| Diferencia máxima contra Keras | **1,9 × 10⁻⁶** |
| Inferencia en la placa | densa **0,24 ms** · convolucional **14,1 ms** |
| Preprocesado | **37 ms** a 640×640 |
| Request interactivo completo | **~100 ms** |
| Foto de 12 MP desde el navegador | **190 ms** (se reduce antes de subir) |
| Pronóstico sintético (7 modelos) | **27 ms** la primera vez, 6 ms con el backtest cacheado |
| Backtest sintético (116 orígenes) | **~0,96 s** la primera vez, después cacheado |
| Pronóstico recursivo (400 pasos) | **~0,11 s** en el portátil; en la placa queda pendiente |
| Armónico | **4 parámetros** · 2,10 °C en temperatura · 0,11 en la sintética |
| Memoria del contenedor `tam-labs` | **10–18 MB**, 0 % de CPU en reposo |
| Imagen `tam-labs` | **15,4 MB** (`scratch`, sin shell) |
| Binario | **~10 MB** con pesos, series, fuentes, UI y KaTeX embebidos |
| Imagen `tam-rag` | **~330 MB** (Python 3.12 + Flask, Gunicorn, `psycopg`, pgvector, `pypdf` y numpy) |
| Memoria de `tam-rag` | **~200 MB** con la biblioteca de circuitos cargada |
| Precalentado del índice léxico | **25 s** al arrancar; después queda en caché |
| Respuesta del agente (circuitos) | **~6 s** con `deepseek-v4.1-flash` |

## Qué no está incluido

- Los binarios compilados (`tam-labs`, `tam-labs-arm64`): se generan con
  `make arm64`; la copia desplegada vive en `/srv/apps/tam-labs/` de la placa.
- El entorno virtual y los datos locales del RAG (`rag-service/.venv`,
  `rag-service/data/`): se recrean con `uv sync --group dev`; las sesiones
  reales viven en PostgreSQL y en el volumen de la placa.
- El `rag.env` de la placa (modo 600) con la API key de OpenCode Go y el token
  del control de Ollama. El repositorio solo incluye `.env.example`.
- `ref/` (imágenes y referencias de TensorFlow): se regenera con
  `tools/make_reference.py` (MNIST) y `tools/series_reference.py` (redes de
  secuencia). La metodología está en `docs/VALIDACION.md`.
- Los modelos `.keras` originales: viven en `../1-Mnist/models/` y no se
  duplican; los pesos exportados sí están en `tam-labs/src/assets/mnist/`.

## Cómo se construye y se despliega

```bash
# tam-labs: binario estático para la placa
cd tam-labs
make arm64

# RAG: desarrollo y pruebas en el PC
cd ../rag-service
uv sync --group dev
cp .env.example .env          # completar OPENCODE_API_KEY
uv run pytest                 # 49 tests, sin red
uv run tam-rag --check

# despliegue en la placa: copiar tam-labs-arm64, compose.yaml y rag-service/
# a /srv/apps/tam-labs y reconstruir (detalle en docs/DESPLIEGUE.md)
ssh <user>@<tailnet-ip> \
  'cd /srv/apps/tam-labs && sudo docker compose up -d --build'
```

La verificación y el rollback están en [`docs/DESPLIEGUE.md`](docs/DESPLIEGUE.md).
Detalle técnico del port en [`tam-labs/README.md`](tam-labs/README.md).

## Documentación

- [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md) — cómo viaja una petición y
  cómo está armado el binario.
- [`docs/VALIDACION.md`](docs/VALIDACION.md) — metodología y resultados de la
  comparación con los modelos originales.
- [`docs/DESPLIEGUE.md`](docs/DESPLIEGUE.md) — contenedores, Caddy, verificación
  y rollback.
- [`docs/AUDITORIA.md`](docs/AUDITORIA.md) — auditoría end-to-end, modelo de
  datos, pruebas y operación.
- [`docs/capturas/`](docs/capturas/) — capturas del servicio desplegado.

## Créditos

- Modelos, cuaderno y app original: actividad `1-Mnist` de TAM.
- MNIST: LeCun et al., 60 000 imágenes de entrenamiento y 10 000 de prueba.
- Temperaturas: Australian Bureau of Meteorology, distribuidas por
  `jbrownlee/Datasets`.
- Pasajeros aéreos: Box & Jenkins (1976), distribuidas por
  `jbrownlee/Datasets`.
- Tipografía IBM Plex, bajo SIL Open Font License 1.1.
- KaTeX, bajo licencia MIT.

## Origen

La actividad base está en `../1-Mnist`: el cuaderno `MLP_mnist.ipynb`, la app
Flask, los modelos `.keras` y el README original. Este directorio no modifica
ese proyecto; lo toma como fuente de los pesos y reproduce su comportamiento.

## Límites conocidos

- El intervalo del 80 % de las series sale de los residuales del backtest, no de
  una calibración bayesiana.
- En pasajeros la red densa pierde contra el modelo lineal porque la serie tiene
  tendencia y la red no la extrapola fuera del rango de entrenamiento. La tabla
  de validación lo muestra sin corregirlo.
- En la sintética el armónico gana porque un coseno puro satisface una recurrencia
  lineal exacta y el período se le da; el lineal queda cerca y las redes no bajan
  de 0,34. En temperatura el armónico de 4 parámetros también queda primero: el
  ciclo anual explica casi todo.
- El armónico asume el período conocido de la serie y no lo estima. Un período
  mal supuesto rompería el ajuste; la página no permite simular ese error.
- El modo recursivo acumula error por construcción. No es un fallo del modelo ni
  del servidor: es el experimento que muestra por qué el mejor predictor a un
  paso no es el mejor en bucle. La banda del 80 % solo aplica al modo directo.
- La ventana no se redimensiona: las redes tienen una entrada de tamaño fijo.
  Se mueve el origen, no el ancho; cambiarlo exigiría reentrenar cada modelo.
- El clasificador convolucional tarda decenas de milisegundos en la placa; es una
  demostración interactiva, no un servicio de alto tráfico.
- El agente RAG depende de OpenCode Go: sin internet o sin la API key no hay
  respuestas. El modelo remoto puede tardar varios segundos; el proxy espera
  hasta 300 s.
- La biblioteca de circuitos exige `text-embedding-3-small`; si se cambia el
  embedding, el botón la rechaza hasta volver a ese modelo.
- El Ollama local solo está disponible si el PC está encendido y en la tailnet.
- La IP de la LAN cambia con la red; la tailnet es la dirección estable.
- El acceso es privado: LAN y tailnet. No está publicado a internet abierto.
