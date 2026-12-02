# Arquitectura

## Recorrido de una petición

```
navegador
   │  http://<lan-ip>/tam/digitos
   ▼
Caddy :80  (host, el único que escucha en la LAN)
   │
   ├── /tam/*      → handle_path (quita /tam) → 127.0.0.1:8003
   │                                            contenedor tam-labs
   └── /*          → 127.0.0.1:8002             panel de monitoreo

contenedor tam-labs (scratch, usuario 65532)
   ├── net/http + assets embebidos (HTML, CSS, JS, fuentes, KaTeX)
   ├── rag_proxy.go    proxy de /api/agente/* hacia http://tam-rag:8010
   ├── internal/mnist      inferencia densa y convolucional
   ├── internal/series     ridge, DNN/RNN/LSTM/GRU y backtest
   ├── internal/regression MLP 1D, ajuste cerrado y métricas
   └── internal/tamw       lector de pesos float32

red interna de Compose (tamnet)
   ├── contenedor tam-rag (Gunicorn)
   │   ├── PDFs originales (volumen data/) y BM25 en memoria
   │   ├── metadatos, chunks y vectores en PostgreSQL
   │   ├── OpenCode Go deepseek-v4.1-flash    generación (API remota)
   │   ├── OpenCode Go text-embedding-3-small vectores (API remota)
   │   └── opcional: control 8011 en el PC → Ollama (bajo demanda)
   └── contenedor tam-db (PostgreSQL 17 + pgvector)
       └── sessions, documents, chunks y embedding (volumen pgdata/)
```

Caddy es el único proceso que abre el puerto 80. La aplicación escucha solo en
`127.0.0.1:8003`, dentro de la red del host. No hay otro puerto publicado y ufw
no se modificó: sigue permitiendo 22, 5353 y 80.

## El binario

Un solo ejecutable estático de ~10 MB con todo adentro:

```
src/
├── main.go              rutas HTTP, subida de imágenes, API
├── http_util.go         gzip, cabeceras de seguridad, helpers
├── internal/
│   ├── tamw/            parser del formato de pesos
│   ├── mnist/           convoluciones, densa, Otsu, centro de masa
│   ├── series/          datos, ridge, DNN/RNN/LSTM/GRU, backtest
│   └── regression/      MLP 1D, ajuste cerrado, métricas y pérdida
├── cmd/validate/        comparación contra TensorFlow
└── assets/
    ├── mnist/           dense.tamw (202 KB), conv.tamw (1,5 MB)
    ├── series/          CSV, pesos TAMW (variantes 16/32/64) y metadatos
    └── web/             HTML, CSS, JS, muestras, fuentes Plex y KaTeX
```

No hay TensorFlow, Python, libc ni shell en la imagen final. El contenedor usa
`FROM scratch` y el binario como única entrada.

## Agente RAG

La vista `/agente` se sirve desde el mismo binario. El flujo de una pregunta es:

```
navegador → /tam/agente (HTML/JS embebidos)
navegador → /tam/api/agente/session | upload | status | chat
Caddy → handle_path /tam/* → Go :8003 → StripPrefix /api/agente
Go → RAG_BASE_URL=http://tam-rag:8010 (red de Compose) → tam-rag (Gunicorn)
tam-rag → OpenCode Go (chat + embeddings); opcional Ollama en el PC
```

`tam-rag` corre en la placa, en el mismo compose, y mantiene una sesión por
navegador con varios PDFs. Cada PDF se extrae página por página con `pypdf`; los
encabezados y pies repetidos se eliminan por frecuencia y el texto se corta por
párrafos y oraciones en fragmentos de 1000 caracteres con 150 de solape. Cada
fragmento guarda `page`, `page_end`, `section` y un `embed_text` con
documento/página. Los metadatos, chunks y vectores viven en PostgreSQL
(`tam-db`); los PDFs en `data/`; el índice BM25 y el vocabulario, en memoria.

La recuperación es híbrida: coseno denso + BM25, con prioridad léxica para
códigos exactos y expansión de consulta cuando la pregunta usa términos que no
aparecen en el corpus. Los aciertos se completan con el fragmento vecino de la
misma página. Si nada supera `RAG_MIN_SCORE`, la respuesta es «No encontré
información suficiente en los documentos cargados.»; no hay compuerta de dominio.

La sesión plantilla de circuitos (cinco PDFs de Kuphaldt, 2 354 páginas y 5 471
fragmentos reindexados) se clona con `POST /preset/circuits`; el TTL no la borra
(`preset: true`) y el clon exige `text-embedding-3-small`.

Por defecto usa OpenCode Go: `deepseek-v4.1-flash` con `reasoning_effort: low`
para el chat y `text-embedding-3-small` para los vectores, con
`OPENCODE_API_KEY`. El selector de modelos cambia chat y embeddings en caliente;
cambiar el embedding resetea el índice y reindexa. El índice léxico se memoiza
por token, se comparte entre la plantilla y sus clones, y se precalcula al
arrancar (`Pipeline.warm`, ~25 s en la placa). El proxy espera hasta 300 s los
encabezados.

La respuesta se transmite como NDJSON (`sources`, `delta`, `refusal`, `error`,
`done`) para que el proxy de Go la reenvíe sin almacenarla. El prompt pide
Markdown básico y LaTeX; el navegador lo renderiza con KaTeX self-hosted y
muestra la respuesta en una tarjeta con fuentes y métricas.

`RAG_BASE_URL` se define en `compose.yaml` como `http://tam-rag:8010`; para
desarrollo local el valor por defecto es `http://127.0.0.1:8010`.



Los `.keras` originales son archivos ZIP con un `model.weights.h5` adentro.
`tools/export_mnist.py` los abre con `h5py` y escribe un formato propio:

```
"TAMW"        4 bytes
versión       uint32
cantidad      uint32
por tensor:   nombre, rango, dimensiones, float32 en orden de fila
```

En Go, `internal/tamw` valida el encabezado y devuelve los tensores. Los kernels
de convolución se reordenan a `[canal_salida][ky][kx][canal_entrada]` para que el
bucle interno lea 32 valores contiguos; las matrices densas se transponen a
`[salida][entrada]`.

## Clasificación de dígitos

1. El navegador dibuja en un canvas de 640×640 o sube una foto. La foto se
   reduce en el cliente al mismo canvas antes de enviarse.
2. El servidor decodifica (PNG, JPEG, WebP, BMP, GIF), compone sobre blanco y
   reduce a un lado máximo de 400 px.
3. Preprocesado: escala de grises, inversión si el borde es claro, umbral de
   Otsu, componente conexo más grande, recorte, escalado a una caja de 20×20
   preservando aspecto y centrado por centro de masa en un canvas de 28×28.
4. La red densa recibe 784 valores en `[0,1]`; la convolucional, la misma imagen
   como 28×28×1. Ambas devuelven softmax sobre 10 clases.
5. La primera convolución se corta aparte para generar los 32 filtros de 3×3 y
   sus 32 mapas; la segunda aporta sus 64 mapas de 24×24. Todo se sirve como PNG.

La convolución se paraleliza por canal de salida con `GOMAXPROCS` goroutines. En
la placa, la convolucional completa tarda 14 ms.

## Series de tiempo

Dos series reales y una sintética. Cada una entrena cuatro arquitecturas con la
misma ventana, normalización y horizonte; en cada origen compiten además los
baselines:

| Modelo | Entrada | Entrenamiento |
| --- | --- | --- |
| Ingenuo | — | repite el último valor |
| Estacional ingenuo | — | repite el valor del ciclo anterior (365 o 12 pasos) |
| Lineal (ridge) | últimos W rezagos | se reajusta en cada origen, hasta 730 observaciones |
| Armónico | índice `t` | 4 coeficientes por mínimos cuadrados en cada origen |
| DNN | ventana W | preentrenado fuera del servidor |
| RNN | secuencia (W, 1) | `SimpleRNN` de 32 unidades, preentrenado |
| LSTM | secuencia (W, 1) | 32 unidades con compuertas, preentrenado |
| GRU | secuencia (W, 1) | 32 unidades con `reset_after`, preentrenado |

Las cuatro redes usan normalización por ventana (`(x - media) / desvío`) y
predicen el desplazamiento respecto del último valor, no el nivel absoluto. Eso
las hace invariantes a la escala y evita que extrapolen una tendencia que nunca
vieron. La inferencia de RNN, LSTM y GRU está implementada a mano: `SimpleRNN`
con tanh, LSTM con las cuatro compuertas y GRU con el sesgo doble de Keras
(entrada y recurrente) y el término recurrente multiplicado por la compuerta de
reset.

El armónico ajusta `nivel + tendencia + a·cos(ωt) + b·sin(ωt)` con
`ω = 2π/período` conocido (365, 12 o el del deslizador sintético). Resuelve las
ecuaciones normales 4×4 con Cholesky en cada origen y evalúa la función en
cualquier `t`; no se realimenta. Es el contraste analítico del cuaderno: con la
base correcta, un coseno no necesita una red.

La serie sintética se genera en el servidor con
`offset + amp·cos(2πt/period + phase) + ruido`, con semilla; el cliente solo
manda los parámetros. El servidor devuelve `values` (observación con ruido) y
`clean` (coseno); el error principal se mide contra `clean` y el error contra
`values` queda como métrica de ruido copiado. Las redes de la sintética se
entrenaron contra `clean` y reconstruyen desde la media de la ventana; las de
las series reales se entrenaron contra la observación y anclan en el último
valor. La sintética trae variantes preentrenadas para ventanas de 16, 32 y 64
puntos con horizonte 16; la variante por defecto es 64 y el servidor selecciona
la que coincide con el ancho pedido. La ventana se puede mover de 8 a 64 puntos;
en un ancho sin variante, o con un horizonte mayor que 16, las redes se ocultan
y quedan el ridge, el armónico, el estacional y el ingenuo, que se reajustan en
cada origen.

El backtest recorre 96 orígenes como máximo (99 en temperatura, 32 en pasajeros,
116 en la sintética), guarda el error por paso y calcula la banda del 80 % con la
raíz del error cuadrático medio de cada horizonte. Se cachea por serie,
parámetros, ventana y horizonte.

La API de pronóstico tiene dos modos. `direct` pide a cada modelo el horizonte
completo (12, 14 o 16) y usa el backtest para la banda. `recursive` pide un paso
a la vez, desplaza la ventana con la predicción y permite hasta 400 pasos; la
respuesta no lleva banda y el frontend dibuja el error absoluto contra el futuro
conocido. El armónico se evalúa en cada `t` sin realimentarse; el ridge usa su
coeficiente a un paso y el estacional repite el ciclo usando predicciones cuando
ya no hay observaciones. Los pronósticos recursivos se cachean por serie,
variante, origen y horizonte.

## Regresión

La vista `/regresion` reproduce las celdas de regresión del cuaderno. El
servidor genera una recta o un coseno, agrega ruido gaussiano y parte el dominio
en entrenamiento y prueba. El split puede ser por interpolación (puntos
mezclados) o por extrapolación (la última parte del dominio queda fuera del
entrenamiento).

El ajuste cerrado resuelve la recta con dos coeficientes y el coseno con tres
coeficientes armónicos usando la frecuencia conocida. El MLP
`1→12→12→1` se entrena en Go con Adam, batches completos y MSE; el endpoint
`POST /api/regresion/train` devuelve la curva de pérdida de entrenamiento y
validación, las predicciones sobre una grilla densa, las métricas de prueba y el
tiempo de entrenamiento. El barrido de learning rate entrena tres veces con
10⁻³, 10⁻² y 10⁻¹. No hay TensorFlow en el servidor.

## Contenedor

```
imagen        tam-labs:1.6.1 · ~10 MB
usuario       65532:65532
rootfs        read-only
capabilities  todas eliminadas
límites       256 MB de RAM, 1,5 CPU, 96 procesos
entorno       GOMEMLIMIT=96MiB
red           127.0.0.1:8003 → 8003/tcp
healthcheck   /tam-labs -healthcheck -probe 127.0.0.1:8003 cada 30 s
```

`GOMEMLIMIT` es importante: sin él, después de procesar fotos grandes el runtime
de Go retenía varios cientos de megabytes. Con el límite, la memoria residente se
mantiene entre 10 y 40 MB incluso con imágenes de 12 MP.
