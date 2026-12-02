# TAM Labs

Port del proyecto de MNIST de TAM a un servicio único en Go, más un banco de
pruebas de series de tiempo con DNN, RNN, LSTM y GRU sobre series reales y una
sintética con coseno y ruido ajustables. Sin TensorFlow en tiempo de
ejecución, sin Python en el servidor y sin dependencias en el contenedor.

## Qué incluye

| Ruta | Contenido |
| --- | --- |
| `/digitos` | Red densa y convolucional sobre un dígito dibujado o subido, con los 32 filtros y mapas de la primera convolución y los 64 mapas de la segunda. |
| `/series` | Cuatro arquitecturas (DNN, RNN, LSTM y GRU), un modelo armónico y tres baselines sobre dos series reales y una sintética ajustable. Separa la coseno limpia de la observación ruidosa, permite cambiar ventana y horizonte, y compara todos los modelos por grupo. |
| `/regresion` | Recta y coseno: ajuste cerrado contra una red 1→12→12→1 entrenada en Go, con curvas de pérdida, split por interpolación o extrapolación y barrido de learning rate. |
| `/tam/modelos` | Mapa técnico: qué modelo hay en cada pestaña, cómo se entrena, se exporta y se ejecuta; inventario, métricas, memoria y latencia medida en el servidor. |
| `/tam/agente` | Agente RAG: carga de PDFs, biblioteca de circuitos, chat con fuentes, Markdown y fórmulas. |
| `/api/...` | API JSON usada por las cinco vistas. |

## Los modelos

| Modelo | Arquitectura | Parámetros | Métrica |
| --- | --- | --- | --- |
| Densa | 784 → 64 → 16 → 10 | 51 450 | 97,13 % en las 10 000 imágenes de prueba |
| Convolucional | Conv 32·3×3 → Conv 64·3×3 → Dense 10 | 387 466 | 98,70 % |

Cada serie entrena las cuatro arquitecturas con la misma ventana, la misma
normalización y el mismo horizonte. El MAE es sobre la región de prueba (en la
sintética, sobre un conjunto de cosenos generados aparte y contra la coseno
limpia; la página evalúa contra la misma señal):

| Serie | DNN | RNN | LSTM | GRU |
| --- | --- | --- | --- | --- |
| Temperatura (14 pasos) | 2,20 °C | 2,18 °C | 2,15 °C | **2,15 °C** |
| Pasajeros (12 pasos) | 33,24 | **24,70** | 30,11 | 31,12 |
| Sintética (64 puntos, 16 pasos) | 0,20 | 0,22 | **0,20** | **0,20** |

El armónico y los baselines no pasan por Keras: el ridge y el armónico se
reajustan en Go en cada origen, y el ingenuo y el estacional son reglas. La
comparación completa con origen móvil está en `docs/VALIDACION.md` y en la
página `/series`.

Los pesos de Keras se exportan una vez a un formato propio (`TAMW`: cabecera de
12 bytes y tensores `float32` en orden de fila) y se embeben en el binario. La
inferencia se implementó a mano: convoluciones `valid`, `Flatten` en orden
`[y][x][canal]`, softmax, preprocesado con Otsu y centro de masa.

## Validación contra TensorFlow

`src/cmd/validate` compara la implementación con las referencias generadas por
`tools/make_reference.py`:

- Precisión sobre las 10 000 imágenes: **97,13 %** y **98,70 %**, idéntica a Keras.
- Diferencia máxima de probabilidad en 200 casos: **1,9 × 10⁻⁶** (densa) y
  **6,0 × 10⁻⁷** (convolucional).
- Preprocesado en 72 imágenes sintéticas: 60 coinciden bit a bit, 12 difieren
  solo en bordes antialias y **ninguna cambia la predicción**.
- Modelos de secuencia: `tools/series_reference.py` reconstruye cada red desde
  el TAMW, carga los mismos pesos en Keras y guarda su predicción para una
  ventana de cada serie. `src/cmd/validateseries` compara los 12 casos; la
  diferencia máxima es **4,2 × 10⁻⁵** (en pasajeros, con valores ~400: error
  relativo ~10⁻⁷).

## Por qué Go

La versión original carga TensorFlow 2.21 y Flask para servir 438 916
parámetros. En esta placa ARM eso significa cientos de megabytes de imágenes y
un arranque lento. El binario actual:

- pesa ~10 MB con pesos, fuentes, series, UI y KaTeX embebidos;
- usa ~12–20 MB de memoria residente;
- arranca en milisegundos;
- se ejecuta en un contenedor `scratch`, sin shell, sin libc y sin capabilities;
- corre con `GOMEMLIMIT=96MiB`, lo que mantiene la RSS alrededor de 35 MB incluso
  después de procesar fotos de 12 megapíxeles.

La página de modelos mide la latencia real en la máquina donde corre y la
muestra; no hay cifras inventadas.

## Series de tiempo

Dos series reales y una sintética:

- Temperaturas mínimas diarias de Melbourne, 1981–1990 (3 650 puntos).
- Pasajeros aéreos mensuales, 1949–1960 (144 puntos).
- **Sintética**: un coseno generado en el servidor con amplitud, período, fase,
  offset y ruido ajustables desde la página. 720 puntos, ventana por defecto 64
  (variantes 16, 32 y 64), horizonte 16.

Cada serie entrena cuatro arquitecturas:

1. **DNN** — dos capas densas de 64 unidades. No tiene memoria de la secuencia.
2. **RNN** — `SimpleRNN` de 32 unidades.
3. **LSTM** — 32 unidades con compuertas de entrada, olvido y salida.
4. **GRU** — 32 unidades con compuertas de actualización y reset.

Todas reciben la misma ventana normalizada con su propia media y desvío. Las
redes de las series reales predicen el desplazamiento respecto del último valor
observado; las de la sintética se entrenan contra la coseno limpia y reconstruyen
desde la media de la ventana, para no anclar la predicción al último punto
ruidoso. Se entrenan una vez fuera del servidor y no se reentrenan durante la
prueba. La sintética trae variantes para ventanas de 16, 32 y 64 puntos con el
mismo horizonte de 16.

Compiten además:

- **Lineal (ridge)** — regresión directa multi-paso sobre los últimos *W*
  rezagos, reajustada en cada origen con hasta 730 observaciones.
- **Armónico (ω fija)** — nivel, tendencia, coseno y seno con el período conocido
  de la serie (365, 12 o el del deslizador sintético). Cuatro coeficientes
  resueltos por mínimos cuadrados en cada origen; no pasa por Keras.
- **Estacional ingenuo** — repite el valor del ciclo anterior (365 o 12 pasos).
- **Ingenuo** — repite el último valor.

En la sintética se separan `values` (la observación con ruido) y `clean` (la
coseno). El error principal se mide contra `clean`; el error contra `values`
mide cuánto ruido copió cada modelo. La tabla de comparación separa las redes
preentrenadas, el ridge reajustado, los oráculos que reciben el período
(armónico y estacional) y los baselines.

**Ventana y horizonte.** La ventana se puede mover de 8 a 64 puntos y el
horizonte directo llega hasta el nativo de cada serie. Las redes de la sintética
tienen variantes para 16, 32 y 64 puntos; en otras ventanas se ocultan y quedan
el ridge, el armónico, el estacional y el ingenuo, que se reajustan en cada
origen. El horizonte nativo de las redes es 16; por encima de eso también se
ocultan. La página lo indica en el panel y en la tabla. El backtest calcula MAE,
RMSE y MASE contra la coseno, skill frente al ingenuo, MAE contra la observación,
el cociente error/σ y la latencia de cada modelo.

**Dos modos de pronóstico.** En *directo* cada red devuelve el horizonte completo
(12, 14 o 16 pasos) de una sola vez y la banda del 80 % sale de los residuales
del ridge. En *recursivo* solo devuelve el paso siguiente, se realimenta con su
propia salida y el horizonte se extiende hasta 400 pasos; la página dibuja el
error absoluto a cada distancia. Es el experimento de las celdas de series del
cuaderno de TAM: allí la RNN era la mejor a un paso y la peor en bucle. Acá se
puede reproducir con las tres series.

Con origen móvil (99, 32 y 116 orígenes) el armónico queda primero en
temperatura —**2,10 °C** con 4 parámetros, por delante de las redes (2,15–2,16)
y del ridge (2,21)— y en la sintética —**0,01 contra la coseno limpia** y 0,11
contra la observación—. Con la ventana por defecto de 64 puntos, las redes de la
sintética quedan en 0,11–0,15 contra la coseno (error/σ 0,70–1,00): aprendieron
la señal y quedaron cerca del piso de ruido. Con ventanas más cortas empeoran
(0,30–0,35 en 32 y 0,61–0,72 en 16), que es justamente la comparación que la
página permite explorar. En pasajeros paga no tener dinámica autorregresiva:
34,6, detrás del ridge (19,8) y de la RNN (24,7). En recursivo la ventaja se
hace más visible: a 400 pasos en temperatura el armónico se mantiene en
**1,93 °C** mientras las redes terminan entre 5,1 y 6,4 y el ingenuo en 4,4.

## Regresión

`/regresion` reproduce las celdas de regresión del cuaderno con dos
experimentos:

- **Recta** `y = m·x + b`: mínimos cuadrados contra un MLP 1→12→12→1.
- **Coseno** `y = c + A·cos(2π·f·x + φ)`: armónico de tres coeficientes con la
  frecuencia conocida contra el mismo MLP, que no recibe la frecuencia.

El MLP se entrena en el servidor, en Go, con Adam y batches completos; la página
devuelve la curva de pérdida de entrenamiento y validación, las métricas de
prueba y el tiempo de entrenamiento. El split puede ser **interpolación**
(puntos mezclados, como el `train_test_split` del cuaderno) o **extrapolación**
(entrenar en la primera parte del dominio y probar en la última). El botón
**Comparar LR** entrena con 10⁻³, 10⁻² y 10⁻¹ y superpone las tres curvas. No
hay TensorFlow en el servidor: `POST /api/regresion/train` ejecuta el
entrenamiento en el mismo binario.

## Estructura

```
tam-labs/
├── src/
│   ├── main.go, http_util.go, rag_proxy.go
│   ├── internal/
│   │   ├── mnist/      inferencia, preprocesado, visualizaciones
│   │   ├── series/     datos, ridge, armónico, DNN/RNN/LSTM/GRU, backtest
│   │   ├── regression/ MLP 1D, ajuste cerrado, métricas y pérdida
│   │   └── tamw/       parser del formato de pesos
│   ├── cmd/validate/          comparación MNIST contra TensorFlow
│   ├── cmd/validateseries/    comparación de las redes de secuencia
│   └── assets/
│       ├── mnist/      dense.tamw, conv.tamw
│       ├── series/     CSV, pesos y metadatos
│       └── web/        HTML, CSS, JS, fuentes Plex y la vista /agente
├── tools/              exportación de pesos, entrenamiento y referencias
├── Dockerfile
├── compose.yaml
└── Makefile
```

## Construir y correr

Requiere Go 1.24 o superior.

```bash
make run          # compila para esta máquina y sirve en 127.0.0.1:8003
make arm64        # binario estático para la Orange Pi
make docker       # imagen local
```

La app escucha en `127.0.0.1:8003` por defecto. En el contenedor se pasa
`-addr 0.0.0.0:8003` y el puerto se publica solo en loopback del host.

La vista `/agente` reenvía `/api/agente/*` al contenedor `tam-rag` por la red
interna de Compose. La URL se toma de `RAG_BASE_URL` (default
`http://127.0.0.1:8010` para desarrollo local):

```bash
# desarrollo: RAG en el PC
RAG_BASE_URL=http://127.0.0.1:8010 ./tam-labs -addr 127.0.0.1:8003

# producción: Compose define RAG_BASE_URL=http://tam-rag:8010
```

El servicio RAG, sus dependencias y los modelos de Ollama están en
`../rag-service/`; no forman parte de este binario.

## Desplegar

El despliegue completo copia `tam-labs-arm64`, `compose.yaml` y `rag-service/`
a `/srv/apps/tam-labs/` y reconstruye las imágenes; `rag.env` y `data/` se
conservan entre despliegues. El paso a paso está en
[`../docs/DESPLIEGUE.md`](../docs/DESPLIEGUE.md).

`compose.yaml` levanta `tam-rag` y `tam-labs`, con `RAG_BASE_URL` apuntando al
contenedor y el volumen `data/` para las sesiones. El `rag.env` de la placa no se
versiona.

Caddy comparte el puerto 80 con el panel de monitoreo. La ruta `/tam/` se
agrega dentro del mismo sitio, sin abrir puertos nuevos ni tocar ufw:

```caddyfile
route {
    redir /tam /tam/ 308
    handle_path /tam/* {
        reverse_proxy 127.0.0.1:8003
    }
    reverse_proxy 127.0.0.1:8002   # el panel de siempre
}
```

El parche está en `deploy/patch-caddy.py` y es idempotente:

```bash
STAMP=$(date +%Y%m%d-%H%M%S)
sudo cp -a /etc/caddy/Caddyfile /etc/caddy/Caddyfile.bak-$STAMP
sudo python3 /tmp/tamlabs-deploy/patch-caddy.py /etc/caddy/Caddyfile
sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
sudo systemctl restart caddy
```

```
http://<lan-ip>/tam/                    (LAN; la IP cambia con la red)
http://<tailnet-ip>/tam/                   (Tailscale, desde cualquier lugar)
http://<tailnet-host>/tam/ (Tailscale, con MagicDNS)
http://<local-host>/tam/      (LAN, con /etc/hosts)
```

Las rutas internas de la app son relativas, así que el prefijo no requiere
ninguna bandera: Caddy lo quita antes de llegar al contenedor.

## Reentrenar

Los scripts de Python necesitan TensorFlow y el proyecto original de MNIST.

```bash
uv venv --python 3.12 py
uv pip install --python py/bin/python tensorflow==2.21.0 h5py numpy pillow scipy opencv-python-headless

py/bin/python tools/export_mnist.py --input <ruta a models> --output src/assets/mnist
py/bin/python tools/train_series.py --output src/assets/series
py/bin/python tools/train_series.py --output src/assets/series --synthetic-only
py/bin/python tools/finalize_synthetic.py
py/bin/python tools/make_reference.py
py/bin/python tools/series_reference.py
```

`--synthetic-only` reentrena las variantes limpias de 16, 32 y 64 puntos y
`finalize_synthetic.py` las evalúa en batch y reescribe `series.json` preservando
las series reales. `make validate` compara MNIST y `make validate-series` compara
las cuatro redes de secuencia contra Keras.

## Fuentes

- MNIST: LeCun et al., 60 000 imágenes de entrenamiento y 10 000 de prueba.
- Temperaturas: Australian Bureau of Meteorology, distribuidas por
  `jbrownlee/Datasets`.
- Pasajeros: Box & Jenkins (1976), distribuidas por `jbrownlee/Datasets`.

## Límites

- El clasificador convolucional tarda decenas de milisegundos en la placa; no
  es un servicio de alto tráfico, es una demostración interactiva.
- Las series son univariadas y de baja frecuencia; no hay soporte multivariado.
- El intervalo del 80 % sale de los residuales del backtest del modelo lineal,
  no de una calibración bayesiana.
- La serie sintética es un coseno: sirve para comparar arquitecturas y ver el
  efecto del ruido, no para concluir cuál gana en datos reales.
- Las redes de la sintética se entrenaron contra la coseno limpia y las de las
  series reales contra la observación. El armónico y el ridge siguen siendo
  competitivos en la sintética porque se reajustan en cada origen y el coseno
  satisface una recurrencia lineal exacta.
- La red de regresión usa `tanh` y no extrapola bien fuera del dominio de
  entrenamiento; el ajuste cerrado sí. La página permite ver las dos cosas con
  el selector de split.
- Con períodos largos respecto de la ventana (por ejemplo 120 puntos con ventana
  32), ninguna red puede inferir el ciclo completo; la página permite explorar
  ese límite.
- El armónico usa el período que se le da: no estima la frecuencia. En la
  sintética sale del deslizador y en las reales del metadato. Un período mal
  supuesto rompería el ajuste, aunque la página no permite simular ese error.
- El modo recursivo acumula error por construcción: no es un fallo del modelo ni
  del servidor, es la lección del experimento. La banda del 80 % solo aplica al
  modo directo, que es el que tiene residuales de backtest por horizonte.
- La latencia del modo recursivo en la placa todavía no está medida; en el
  portátil de desarrollo, 400 pasos tardan alrededor de 0,1 s.
