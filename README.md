# Teoría de Aprendizaje de Máquina · 2026-2

**Tres entregas: métodos kernel, inferencia en el borde y una aplicación Android offline.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Go](https://img.shields.io/badge/Go-1.24-00ADD8?logo=go&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white)
![Kotlin](https://img.shields.io/badge/Kotlin-2.1-7F52FF?logo=kotlin&logoColor=white)
![Android](https://img.shields.io/badge/Android-8.0%2B-3DDC84?logo=android&logoColor=white)

Este repositorio reúne las entregas del curso **Teoría de Aprendizaje de Máquina**
(2026-2). Cada entrega conserva su propio código, documentación y evidencia. El
recorrido va de los fundamentos matemáticos del Parcial 1 a un servicio de
inferencia y RAG que corrió en una Orange Pi 4A, y termina en **Eco**, una
aplicación Android que ejecuta sus modelos en el teléfono.

## Contenido

| # | Entrega | Qué demuestra | Evidencia |
| --- | --- | --- | --- |
| 1 | [Parcial 1](#parcial-1) | Métodos kernel, MMD y estimadores de regresión | Cuaderno y PDF |
| 2 | [Orange Server](#orange-server) | DNN/CNN, series de tiempo, regresión y RAG en el borde | Código, capturas y documentación |
| 3 | [Proyecto final](#eco) | App Android con ML, visión y voz en el dispositivo | Repositorio y APK |

## Mapa del repositorio

Las carpetas están separadas por tipo de entregable. No existe un entorno único
para todo el repositorio: cada proyecto se reproduce por separado.

```text
Curso_2026/
├── Parciales/
│   └── Parcial_1/                  Primera entrega
│       ├── Parcial_1_TAM_solucion_f.ipynb
│       └── Solucion.pdf
├── Actividades/
│   ├── 1-Mnist/                    Modelos base de la segunda entrega
│   └── 2-Orange-Server/            Segunda entrega completa
│       ├── tam-labs/               Servicio Go, UI, series y regresión
│       ├── rag-service/            Agente RAG
│       ├── ollama-control/         Control opcional de Ollama
│       └── docs/                   Arquitectura, validación y despliegue
├── Talleres/
│   └── 1-taller_repaso/            Material de apoyo
└── README.md
```

El proyecto final no se copia en este repositorio: vive en
[`juan-villota-b/Eco_mobile`](https://github.com/juan-villota-b/Eco_mobile)
para conservar su historial, sus releases y su APK.

`Talleres/1-taller_repaso/` conserva el taller de clasificación supervisada,
k-NN y métricas como material de apoyo; no forma parte de las tres entregas.

## Herramientas usadas

| Capa | Herramientas |
| --- | --- |
| Modelado y análisis | Python 3.12, NumPy, Matplotlib, PyTorch/torchvision, TensorFlow/Keras, scikit-learn |
| Servicio en el borde | Go 1.24, `net/http`, Docker, Caddy, Tailscale, PostgreSQL 17 + pgvector |
| RAG | Flask, Gunicorn, `pypdf`, BM25, OpenCode Go, Ollama |
| App Android | Kotlin 2.1, Jetpack Compose, ONNX Runtime, sherpa-onnx, Moonshine, Silero VAD |
| Calidad y entorno | uv, pytest, Gradle, Jupyter, Git |

---

<a id="parcial-1"></a>
## 🧮 Primera actividad — Parcial 1

La primera actividad del portafolio fue el **Parcial 1**, sobre métodos kernel,
espacios de características y formulación matricial. Los documentos viven en
`Parciales/Parcial_1/`; la solución está en un cuaderno autocontenido y en su
versión PDF.

| Documento | Formato | Contenido |
| --- | --- | --- |
| [`Parcial_1_TAM_solucion_f.ipynb`](Parciales/Parcial_1/Parcial_1_TAM_solucion_f.ipynb) | Cuaderno | Solución ejecutable con las tres secciones |
| [`Solucion.pdf`](Parciales/Parcial_1/Solucion.pdf) | PDF | Versión imprimible con figuras y análisis |

### Qué se resolvió

- **1.5 — Cuatro estimadores de regresión.** Mínimos cuadrados (LS), mínimos
  cuadrados regularizados (RLS), máxima verosimilitud (ML) y máximo a posteriori
  (MAP) sobre los mismos datos, con separación train/test, métricas y figura
  comparativa.
- **2.4 — MMD entre MNIST y Fashion-MNIST.** Kernel gaussiano, elección de
  `σ` por la mediana de las distancias, matrices de Gram y cálculo del MMD².
- **2.4.10 — Similitud entre las clases 0–9 de MNIST.** Matriz completa de
  MMD² entre dígitos, con análisis de qué pares se parecen más y cuáles menos.

### Hallazgos

> **LS y ML coinciden; RLS y MAP coinciden.** Con `λ = 1` la prueba mejora un
> poco a cambio de un ligero aumento del sesgo en entrenamiento.
>
> El MMD² entre dos mitades del mismo dataset es ≈ **0.0014**, mientras que
> entre clases distintas de MNIST va de **0.0365 a 0.3270**. MNIST vs
> Fashion-MNIST da **0.1274**. Todos los pares de dígitos distintos superan el
> ruido muestral entre ≈27 y ≈239 veces.

**Herramientas:** NumPy, Matplotlib, torchvision y Jupyter. La semilla
`20261011` fija la reproducibilidad. El cuaderno genera sus datos y descarga
MNIST/Fashion-MNIST, así que no depende de archivos previos.

---

<a id="orange-server"></a>
## 🍊 Segunda entrega — Orange Server

> [!WARNING]
> **El servidor está apagado en este momento.** La Orange Pi 4A no está
> publicando la página `/tam/*`. El código, las capturas y la documentación se
> conservan para reproducción; el despliegue completo se describe en
> [`docs/DESPLIEGUE.md`](Actividades/2-Orange-Server/docs/DESPLIEGUE.md).

La segunda entrega tomó el clasificador de MNIST de
[`Actividades/1-Mnist`](Actividades/1-Mnist/README.md) —Flask + TensorFlow— y lo
reescribió como un único binario de Go con los pesos embebidos. Sobre esa base se
agregaron un laboratorio de series de tiempo, uno de regresión y un agente RAG.
Todo corrió en Docker sobre una **Orange Pi 4A** (Debian 12 arm64, 4 GB de RAM,
8 núcleos Cortex-A55), detrás de Caddy y accesible solo por LAN y Tailscale.

### Una página, cuatro laboratorios

| Ruta | Laboratorio | Qué muestra |
| --- | --- | --- |
| `/tam/` | Portada | Qué corre, cuánto pesa y enlaces a los laboratorios |
| `/tam/digitos` | Visión | Red densa y convolucional en paralelo, filtros y mapas de activación |
| `/tam/series` | Series de tiempo | DNN, RNN, LSTM, GRU, ridge y armónico; ventanas, modo directo/recursivo y backtest |
| `/tam/regresion` | Regresión | MLP 1D contra el ajuste cerrado de una recta o un coseno, con MSE, MAE y R² |
| `/tam/agente` | RAG | PDFs por sesión, biblioteca de circuitos, chat con fuentes y modelos remotos |

### Arquitectura

```text
Navegador (LAN / Tailscale)
        │
        ▼
Caddy :80 ── /tam/* ──► tam-labs · Go :8003
                          ├── /digitos     DNN + CNN con pesos TAMW embebidos
                          ├── /series      ridge · armónico · DNN · RNN · LSTM · GRU
                          ├── /regresion   MLP 1D + ajuste cerrado
                          └── /agente ───► tam-rag · Flask/Gunicorn :8010
                                             ├── OpenCode Go (chat + embeddings)
                                             ├── Ollama local (opcional, en el PC)
                                             └── tam-db · PostgreSQL 17 + pgvector
```

Caddy es el único proceso que escucha en el puerto 80. La aplicación vive en
`127.0.0.1:8003`, y el RAG y PostgreSQL quedan en la red interna de Compose. La
imagen de `tam-labs` es `scratch`: no incluye TensorFlow, Python, libc ni shell.

### Modelos

| Modelo | Arquitectura | Parámetros | Test |
| --- | --- | ---: | ---: |
| Red densa | `784 → 64 → 16 → 10` (relu, softmax) | 51 450 | **97.13 %** |
| Red convolucional | `Conv2D 32 → Conv2D 64 → Flatten → 10` | 387 466 | **98.70 %** |

Los pesos se exportaron desde los `.keras` a un formato propio (`TAMW`) y se
verificaron contra Keras: la diferencia máxima es **1.9 × 10⁻⁶**. La convolución
se paraleliza por canal de salida y tarda **14.1 ms** en la placa; la densa,
**0.24 ms**.

En series de tiempo se comparan seis predictores sobre pasajeros aéreos
(Box & Jenkins) y una serie sintética con coseno, fase, offset y ruido
ajustables:

- **Redes:** DNN, RNN, LSTM y GRU, con ventanas de 16/24/32 en pasajeros y
  16/32/64 en la sintética.
- **Baselines:** ridge y un modelo armónico de cuatro parámetros.
- **Evaluación:** modo directo y recursivo, banda del 80 %, backtest con origen
  móvil y curva de error.

El laboratorio de regresión entrena un **MLP 1D de 12 unidades ocultas** y lo
compara con el ajuste cerrado de una recta o un coseno. Permite interpolación y
extrapolación, y reporta MSE, MAE, R² y cantidad de parámetros.

El agente RAG extrae los PDFs página por página con `pypdf`, elimina encabezados
y pies repetidos y corta el texto en fragmentos de 1000 caracteres con 150 de
solape. La recuperación es híbrida: **coseno denso + BM25**, con prioridad
léxica para códigos exactos y expansión de consulta. Cada respuesta incluye
documento y página. La biblioteca de circuitos de Kuphaldt tiene **2 354
páginas** y **5 471 fragmentos**; se clona sin reindexar y la plantilla
sobrevive al TTL de 48 horas.

Por defecto usa **OpenCode Go** (`deepseek-v4.1-flash` para el chat y
`text-embedding-3-small` para los vectores), así que funciona sin el PC
encendido. El botón **Ollama en tu PC** enciende Ollama bajo demanda, solo para
conversación, y lo apaga al cerrar la pestaña o perder el lease.

### Rendimiento

| Métrica | Resultado |
| --- | --- |
| Precisión en las 10 000 imágenes de prueba | **97.13 %** densa · **98.70 %** convolucional |
| Diferencia máxima contra Keras | **1.9 × 10⁻⁶** |
| Inferencia en la placa | densa **0.24 ms** · convolucional **14.1 ms** |
| Request interactivo completo | **~100 ms** |
| Foto de 12 MP desde el navegador | **190 ms** (se reduce antes de subir) |
| Pronóstico sintético (6 modelos) | **27 ms** la primera vez, **6 ms** con caché |
| Backtest de pasajeros (32 orígenes) | **160 ms** la primera vez, después cacheado |
| Imagen `tam-labs` | **15.4 MB** (`scratch`, sin shell) |
| Binario | **~10 MB** con pesos, series, fuentes, UI y KaTeX |
| Memoria de `tam-labs` | **10–18 MB**, 0 % de CPU en reposo |
| Imagen `tam-rag` | **~330 MB** |
| Memoria de `tam-rag` | **~200 MB** con la biblioteca cargada |
| Respuesta del agente | **~6 s** con `deepseek-v4.1-flash` |
| Pruebas del RAG | **49 tests**, sin red |

### Capturas

| Portada | Clasificación de dígitos |
| --- | --- |
| <a href="Actividades/2-Orange-Server/docs/capturas/inicio.png"><img src="Actividades/2-Orange-Server/docs/capturas/inicio.png" width="360" alt="Portada del laboratorio"></a> | <a href="Actividades/2-Orange-Server/docs/capturas/digitos.png"><img src="Actividades/2-Orange-Server/docs/capturas/digitos.png" width="360" alt="Dos modelos clasificando un 3"></a> |

| Series de tiempo | Foto de 12 MP |
| --- | --- |
| <a href="Actividades/2-Orange-Server/docs/capturas/series.png"><img src="Actividades/2-Orange-Server/docs/capturas/series.png" width="360" alt="Cuatro arquitecturas, ventana móvil y backtest"></a> | <a href="Actividades/2-Orange-Server/docs/capturas/digito-foto.png"><img src="Actividades/2-Orange-Server/docs/capturas/digito-foto.png" width="360" alt="Resultado tras subir una foto de 12 megapíxeles"></a> |

### Alcance y límites

- El agente depende de OpenCode Go: sin internet o sin la API key no hay
  respuestas. Ollama local solo está disponible si el PC está encendido y en la
  tailnet.
- La banda del 80 % sale de los residuales del backtest, no de una calibración
  bayesiana.
- El modo recursivo acumula error por construcción; es el experimento que
  muestra por qué el mejor predictor a un paso no es el mejor en bucle.
- Las ventanas están limitadas a las variantes entrenadas (16/24/32 y 16/32/64);
  cambiar el ancho exige reentrenar.
- El modelo armónico asume el período conocido de la serie y no lo estima.
- El acceso fue privado (LAN y tailnet), no internet abierto.

### Documentación y reproducción

- [`Actividades/2-Orange-Server/README.md`](Actividades/2-Orange-Server/README.md) — visión general, números y límites.
- [`docs/ARQUITECTURA.md`](Actividades/2-Orange-Server/docs/ARQUITECTURA.md) — recorrido de una petición y estructura del binario.
- [`docs/VALIDACION.md`](Actividades/2-Orange-Server/docs/VALIDACION.md) — comparación contra TensorFlow.
- [`docs/DESPLIEGUE.md`](Actividades/2-Orange-Server/docs/DESPLIEGUE.md) — contenedores, Caddy, verificación y rollback.
- [`tam-labs/README.md`](Actividades/2-Orange-Server/tam-labs/README.md) — detalle técnico del port.
- [`rag-service/README.md`](Actividades/2-Orange-Server/rag-service/README.md) — ingesta, recuperación y modelos.

```bash
# Servicio Go en local
cd Actividades/2-Orange-Server/tam-labs
make build && make run          # http://127.0.0.1:8003
make validate                   # comparación contra las referencias de TensorFlow

# RAG en local
cd Actividades/2-Orange-Server/rag-service
uv sync --group dev
uv run tam-rag --check
uv run pytest
```

---

<a id="eco"></a>
## 📱 Proyecto final — Eco

La implementación final del curso es **Eco**, una app Android pensada para
personas con baja visión: lee billetes, cuenta efectivo, lleva la billetera,
anota gastos, pone recordatorios y conversa en español. Todo ocurre en el
teléfono.

> **Repositorio:** <https://github.com/juan-villota-b/Eco_mobile>
>
> **APK:** [Releases](https://github.com/juan-villota-b/Eco_mobile/releases/latest)
> · **Licencia:** MIT (los modelos y dependencias tienen sus propias licencias)

| | |
| --- | --- |
| Plataforma | Android 8.0 (API 26) o superior |
| Arquitecturas | `arm64-v8a` y `x86_64` |
| Versión | 1.1.1 (`versionCode 4`) |
| APK | ~107 MB |
| Pruebas JVM | 146 tests, 0 fallos |
| Estado | APK firmado para sideload; no está en Google Play |

| Ahora | Cámara | Billetera | Avanzado |
| --- | --- | --- | --- |
| <a href="https://github.com/juan-villota-b/Eco_mobile/blob/main/docs/images/android-now.png"><img src="https://raw.githubusercontent.com/juan-villota-b/Eco_mobile/main/docs/images/android-now.png" width="200" alt="Pantalla principal de Eco"></a> | <a href="https://github.com/juan-villota-b/Eco_mobile/blob/main/docs/images/android-camera.png"><img src="https://raw.githubusercontent.com/juan-villota-b/Eco_mobile/main/docs/images/android-camera.png" width="200" alt="Detección de un billete de 10.000"></a> | <a href="https://github.com/juan-villota-b/Eco_mobile/blob/main/docs/images/android-wallet.png"><img src="https://raw.githubusercontent.com/juan-villota-b/Eco_mobile/main/docs/images/android-wallet.png" width="200" alt="Historial de la billetera"></a> | <a href="https://github.com/juan-villota-b/Eco_mobile/blob/main/docs/images/android-advanced.png"><img src="https://raw.githubusercontent.com/juan-villota-b/Eco_mobile/main/docs/images/android-advanced.png" width="200" alt="Pantalla avanzada con modelos y métricas"></a> |

### Qué hace

| Área | Detalle |
| --- | --- |
| **Billetes** | Detector y clasificador ONNX de 7 denominaciones, sin OCR, con cajas y confianza |
| **Voz** | Moonshine Base ES + sherpa-onnx + Silero VAD; push-to-talk y manos libres, offline |
| **Billetera** | Abre contando billetes, confirma, reintenta, guarda historial y descuenta cada compra |
| **Gastos y cálculo** | Anota compras, consulta totales, sumas, restas, porcentajes y vueltas en pesos |
| **Recordatorios** | Alarmas, temporizadores y recordatorios con `AlarmManager` |
| **Memoria y multi-orden** | Recuerda la última pregunta, respuesta o gasto; ejecuta órdenes concatenadas |
| **Accesibilidad** | UI de bajo ruido visual, texto grande, repetición por voz, volumen y batería |
| **Online opcional** | Clima (Open-Meteo) y noticias (Google News RSS); el resto es local |

### Cómo funciona

Eco separa lo crítico de lo conversacional. La hora, el dinero, el conteo, la
billetera y los recordatorios son código determinístico; el router de texto solo
elige qué herramienta ejecutar.

```text
┌─────────────────────────────────────────────────────────────┐
│ UI Compose (Ahora / Avanzado)                               │
│  cámara · conversación · ajustes · métricas · catálogo       │
└───────────────────────┬─────────────────────────────────────┘
                        │ EcoActions
┌───────────────────────▼─────────────────────────────────────┐
│ AgentEngine                                                 │
│  pendientes · multi-orden · memoria · trazas · ejecución     │
└───────┬──────────────────────────────────┬──────────────────┘
        │                                  │
┌───────▼─────────────────┐   ┌────────────▼─────────────────┐
│ AgentRouter             │   │ IntentRouter                 │
│ reglas determinísticas  │   │ TF-IDF + regresión logística │
│ hora, dinero, conteo    │   │ 32 clases · 18 000 features  │
└───────┬─────────────────┘   └────────────┬─────────────────┘
        └────────────────┬─────────────────┘
                         ▼
        Tools determinísticas + stores JSON locales
        visión ONNX · voz sherpa-onnx · TTS · AlarmManager
```

1. El usuario escribe o habla.
2. Si hay un pendiente (confirmación o slot), se resuelve primero.
3. `ClauseSplitter` detecta multi-orden sin partir números, horas ni porcentajes.
4. Para cada cláusula, `AgentRouter` intenta una regla determinística.
5. Si no hay regla, `IntentRouter` elige una herramienta.
6. `AgentEngine` ejecuta la tool, actualiza el store y genera una respuesta corta.
7. La UI muestra el chip de tool, la respuesta y, en Avanzado, la traza.

### Modelos de IA y ML

#### 1. Router de intenciones

| Dato | Valor |
| --- | ---: |
| Clases | 32 (30 tools + `chat` + `unknown`) |
| Features | 18 000 |
| Vectorizador | TF-IDF L2 sobre palabras y n-gramas de caracteres 3–5 |
| Clasificador | Regresión logística (`SGDClassifier`, `log_loss`) |
| Archivo | `intent_model.json`, 5.2 MB |
| Inferencia | Kotlin puro, sin ONNX ni tokenizer externo |
| Dataset | 75 033 ejemplos: 54.4 % frases limpias, 45.6 % ruido ASR |

La **regresión logística** se usa aquí como clasificador lineal: estima una
probabilidad por clase y devuelve la de mayor probabilidad. No estima un valor
numérico continuo. El modelo se entrena con scikit-learn y se exporta a JSON;
el teléfono solo hace productos punto y softmax. Los cálculos de dinero,
porcentajes y vueltas son código determinístico, no un modelo de regresión.

| Split | Accuracy |
| --- | ---: |
| `heldout_clean` | 99.38 % |
| `heldout_asr` | 99.38 % |
| `test_asr` | 97.38 % |
| `test_hard` | 96.57 % |
| `test_clean` | 99.92 % |

Si la confianza o el margen entre las dos mejores clases son bajos, el asistente
pide una aclaración en vez de ejecutar una acción crítica. El umbral es 0.45 para
las tools críticas y 0.30 para el resto, con un margen mínimo de 0.06. El divisor
de multi-orden acierta **99.20 % exact** en 2 000 órdenes concatenadas.

#### 2. Visión

- Detector ONNX de una clase + clasificador de **7 denominaciones**.
- Sin OCR: no se lee texto impreso ni se usan modelos de lenguaje para visión.
- El frame se recorta al área visible del visor y se procesa en el dispositivo.
- Ni el audio ni las imágenes salen del teléfono.

#### 3. Voz

| Dato | Valor |
| --- | --- |
| Modelo | Moonshine Base ES v2, cuantizado |
| Parámetros | ~62 M |
| Tamaño | ~63 MB |
| Runtime | sherpa-onnx 2.0.4 (JNI `arm64-v8a` / `x86_64`) |
| VAD | Silero VAD, ventana de 512 muestras a 16 kHz |
| Captura | 16 kHz mono PCM16, push-to-talk y manos libres |
| Puntuación | Sí; el texto se normaliza después |

En el Infinix X6850 (Android 16), el modelo cargó en ~1.3 s y transcribió un
audio de 5.33 s en ~4.6 s con 2 hilos. Moonshine se eligió frente a Vosk small
porque acierta la frase completa y agrega puntuación; Vosk queda como alternativa
descargable.

#### 4. Decisiones de ingeniería

- **Reglas determinísticas para lo crítico.** El router nunca calcula dinero,
  hora ni recordatorios: solo elige la herramienta. Los argumentos y el
  resultado los produce código Kotlin.
- **Un modelo lineal en vez de un transformer.** Se evaluó un candidato de
  transformer y se pausó: el router lineal pesa 5.2 MB, infiere en Kotlin puro y
  alcanza 96.57–99.92 % según el split. Para 32 clases y órdenes cortas, el
  costo de un transformer no se justificaba.
- **Offline por defecto.** Solo clima y noticias consultan internet; no hay
  cuentas, analytics, publicidad ni telemetría. El modo Ollama es opcional, local
  en la red, y solo se usa para conversación cuando se dice “Eco”.
- **Pruebas en el dispositivo.** 146 tests JVM, una matriz de 5 grupos de frases
  en el Infinix (5/5) y una prueba instrumentada de voz.

### Estado y límites

- Versión **1.1.1**, APK release firmado y probado en un Infinix X6850
  (Android 16, `arm64-v8a`) y en el AVD `eco` (Android 35, `x86_64`).
- La voz está validada con una prueba instrumentada y micrófono; falta la
  evaluación con 30–50 comandos de la voz real del usuario.
- El modelo Moonshine tiene licencia **no comercial**. Para distribución
  comercial hay que reemplazarlo o licenciarlo aparte.
- La app no está publicada en Google Play: se instala como APK (`sideload`).

### Documentación del proyecto

- [`docs/architecture.md`](https://github.com/juan-villota-b/Eco_mobile/blob/main/docs/architecture.md) — capas, flujo de una orden y límites de determinismo.
- [`docs/intent-router.md`](https://github.com/juan-villota-b/Eco_mobile/blob/main/docs/intent-router.md) — router, dataset, métricas y multi-orden.
- [`docs/asr.md`](https://github.com/juan-villota-b/Eco_mobile/blob/main/docs/asr.md) — Moonshine, sherpa-onnx, VAD y evaluación.
- [`docs/testing.md`](https://github.com/juan-villota-b/Eco_mobile/blob/main/docs/testing.md) — tests JVM y pruebas instrumentadas.
- [`docs/privacy.md`](https://github.com/juan-villota-b/Eco_mobile/blob/main/docs/privacy.md) — datos, permisos y conexiones.

```bash
git clone https://github.com/juan-villota-b/Eco_mobile.git
```

El README del repositorio describe los requisitos, la descarga de modelos, la
compilación y la instalación del APK. Eco cierra el recorrido del curso: de los
métodos kernel del Parcial 1 al aprendizaje automático en el dispositivo, sin
depender de la nube para las decisiones críticas.

---

<sub>Documentación del curso 2026-2. Los enunciados originales viven en `.ref/` y
no se versionan. Las capturas de la segunda entrega se tomaron con el servicio
desplegado; el servidor está apagado en la actualidad.</sub>
