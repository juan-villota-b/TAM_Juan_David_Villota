# Validación

La implementación en Go se compara contra los modelos originales de Keras, no
contra una versión "parecida". Las referencias se generaron una sola vez en el
laptop con TensorFlow 2.21 (`tools/make_reference.py`) y se guardaron en
`ref/`; el servidor no ejecuta TensorFlow. Ese directorio no se versiona por
tamaño (7,5 MB); se regenera con el script y el conjunto de MNIST.

## Precisión en MNIST

Conjunto de prueba completo: 10 000 imágenes que los modelos nunca vieron.

| Modelo | TensorFlow / Keras | Go | Diferencia |
| --- | --- | --- | --- |
| Red densa (784 → 64 → 16 → 10) | 97,13 % | **97,13 %** | 0 |
| Convolucional (32 y 64 filtros 3×3) | 98,70 % | **98,70 %** | 0 |

La coincidencia es exacta en las 10 000 imágenes. Una corrida sobre un
subconjunto de 1000 imágenes puede variar unas décimas por muestreo; el número
que vale es el del conjunto completo.

## Probabilidades

Sobre 200 imágenes de referencia se comparó la distribución completa de salida,
no solo la clase ganadora:

| Modelo | Diferencia máxima absoluta |
| --- | --- |
| Densa | **1,88 × 10⁻⁶** |
| Convolucional | **5,96 × 10⁻⁷** |

Es el orden esperado por el orden de acumulación de `float32`, no un error de
implementación. Dos detalles que sí eran errores y se corrigieron durante el
port:

- `Flatten` de Keras usa el orden `[y][x][canal]`. La primera versión guardaba
  planos por canal y la convolucional caía a 8 % de precisión.
- Los kernels de `Conv2D` vienen como `[ky][kx][entrada][salida]`. Se reordenan a
  `[salida][ky][kx][entrada]` para que el bucle interno sea contiguo.

## Preprocesado

Se generaron 72 imágenes sintéticas a partir de dígitos de prueba: 24 en formato
MNIST (tinta blanca sobre negro), 24 tipo foto (tinta negra sobre papel claro,
con desenfoque y ruido) y 24 con marco ancho y fondo negro. Para cada una se
comparó el canvas de 28×28 que produce el pipeline de Python (OpenCV + SciPy)
contra el de Go.

| Métrica | Resultado |
| --- | --- |
| Casos con coincidencia bit a bit | **60 / 72** |
| Peor error absoluto medio | **10,2 / 255** (solo bordes antialias) |
| Cambios de predicción por el preprocesado | **0 / 72** |

Las 12 diferencias son de un píxel en el borde, por la interpolación al reducir.
Ninguna cambia la clase predicha por ninguno de los dos modelos.

### Modelos de secuencia

`tools/series_reference.py` reconstruye cada red desde el TAMW, carga los mismos
pesos en Keras y guarda su predicción para una ventana de cada serie.
`src/cmd/validateseries` compara los 12 casos: la diferencia máxima es
**4,2 × 10⁻⁵** en pasajeros (valores ~400, error relativo ~10⁻⁷); en temperatura
y en la sintética queda por debajo de 10⁻⁶.

Antes del entrenamiento se verificaron las ecuaciones de `SimpleRNN`, `LSTM` y
`GRU` contra Keras con pesos aleatorios: la diferencia máxima fue ~3 × 10⁻⁸. El
único detalle no obvio es el sesgo de GRU: Keras usa dos filas (entrada y
recurrente) y el término recurrente entra multiplicado por la compuerta de reset.

## Rendimiento en la Orange Pi 4A

Medido en la placa con el contenedor en producción, sobre peticiones calientes
(la primera incluye cachés frías).

| Operación | Tiempo |
| --- | --- |
| Red densa | 0,24 ms |
| Red convolucional | 14,1 ms |
| Preprocesado 640×640 | 37 ms |
| Request completo por LAN/tailnet | ~100 ms |
| Foto de 12 MP subida desde la interfaz | 190 ms |
| Pronóstico sintético (6 modelos) | 27 ms la primera vez, 6 ms con el backtest cacheado |
| Backtest de 99 orígenes (temperatura) | 940 ms, luego cacheado |
| Backtest de 116 orígenes (sintética) | 960 ms, luego cacheado |
| Memoria del contenedor | 11–18 MB |
| CPU en reposo | 0 % |

El preprocesado bajó de ~100 ms a 37 ms al reducir la imagen a 400 px antes del
umbral y al reemplazar la interpolación Catmull-Rom por bilineal aproximada. La
foto de 12 MP no llega completa al servidor: el navegador la dibuja en el canvas
de 640×640 y envía ese PNG.

La primera inferencia después de un periodo de inactividad puede tardar ~100 ms
porque el gobernador de frecuencia baja el reloj; en caliente son 14 ms. La
página de modelos muestra la latencia del último request real de la convolucional,
no un benchmark en frío.

## Series de tiempo

Cada serie entrena cuatro arquitecturas con la misma ventana, normalización y
horizonte, y compite contra un armónico y tres baselines. El backtest recorre
orígenes de la región de prueba; el MAE está en las unidades de cada serie. Los
números salen de `GET /api/series/backtest` sobre el binario actual.

**Temperatura mínima diaria — 99 orígenes, 14 pasos:**

| Modelo | MAE | RMSE | Skill vs ingenuo |
| --- | --- | --- | --- |
| Armónico (4 par.) | **2,10 °C** | 2,69 | 23,5 % |
| GRU | 2,15 °C | 2,78 | 22,0 % |
| DNN | 2,16 °C | 2,77 | 21,6 % |
| LSTM | 2,16 °C | 2,78 | 21,5 % |
| RNN | 2,16 °C | 2,79 | 21,4 % |
| Lineal (ridge) | 2,21 °C | 2,83 | 19,8 % |
| Ingenuo | 2,75 °C | 3,49 | — |
| Estacional ingenuo | 3,06 °C | 3,86 | −11,2 % |

**Pasajeros aéreos mensuales — 32 orígenes, 12 pasos:**

| Modelo | MAE | RMSE | Skill vs ingenuo |
| --- | --- | --- | --- |
| Lineal (ridge) | **19,8** | 24,9 | 72,9 % |
| RNN | 24,7 | 30,6 | 66,2 % |
| LSTM | 30,1 | 36,7 | 58,8 % |
| GRU | 31,1 | 36,7 | 57,4 % |
| DNN | 33,2 | 40,0 | 54,5 % |
| Armónico (4 par.) | 34,6 | 48,2 | 52,6 % |
| Estacional ingenuo | 35,2 | 41,3 | 51,8 % |
| Ingenuo | 73,1 | 93,0 | — |

**Sintética — 116 orígenes, 16 pasos, ventana 64, coseno por defecto (2·cos(2πt/48)+2,5, ruido 0,15) y objetivo limpio:**

| Modelo | MAE limpia | RMSE | MAE observación | Error/σ | Skill vs ingenuo |
| --- | --- | --- | --- | --- | --- |
| Armónico (4 par.) | **0,012** | 0,015 | 0,114 | 0,08 | 99,1 % |
| Lineal (ridge) | 0,050 | 0,063 | 0,123 | 0,33 | 96,1 % |
| GRU | 0,106 | 0,141 | 0,154 | 0,70 | 91,7 % |
| LSTM | 0,113 | 0,149 | 0,160 | 0,76 | 91,1 % |
| DNN | 0,115 | 0,144 | 0,162 | 0,76 | 91,0 % |
| RNN | 0,151 | 0,194 | 0,184 | 1,00 | 88,2 % |
| Ingenuo | 1,273 | 1,581 | 1,277 | 8,49 | — |

En pasajeros la red densa pierde porque la serie crece y el modelo preentrenado
no extrapola la tendencia; la RNN es la mejor red, pero el lineal reajustado
gana. El armónico con tendencia tampoco alcanza al ridge: sin dinámica
autorregresiva no puede seguir el crecimiento. En temperatura el armónico de
cuatro parámetros gana a las cuatro redes: el ciclo anual explica casi todo y el
ruido meteorológico pone el piso. En la sintética, con la ventana de 64, el
armónico baja a 0,012 contra la coseno y 0,114 contra la observación; el ridge
queda en 0,050/0,123. Las redes se reentrenaron contra la coseno limpia y
quedaron en 0,106–0,151 (error/σ 0,70–1,00): aprendieron la señal y se acercaron
al piso de ruido. Con ventanas de 32 y 16 empeoran (0,30–0,35 y 0,61–0,72), que
es el efecto que la página permite explorar. La tabla se calcula con la ventana
por defecto de 64 puntos.

**Modo recursivo — temperatura, origen 1989-07-02, 400 pasos:**

| Modelo | MAE | Error final |
| --- | --- | --- |
| Armónico | **1,93 °C** | 0,03 °C |
| Estacional ingenuo | 2,86 °C | 2,70 °C |
| Lineal (ridge) | 3,00 °C | 4,09 °C |
| Ingenuo | 4,43 °C | 0,70 °C |
| RNN | 5,12 °C | 1,64 °C |
| LSTM | 5,59 °C | 2,21 °C |
| DNN | 6,39 °C | 3,14 °C |
| GRU | 6,45 °C | 3,22 °C |

En recursivo cada modelo entrega un solo paso y se alimenta de su propia salida:
el error se acumula y el horizonte se extiende hasta 400 pasos. Es el experimento
del cuaderno de TAM, donde la mejor red a un paso era la peor en bucle. El error
final no cuenta toda la historia: el ingenuo termina cerca por casualidad, pero
su MAE es 4,43. En la sintética pasa lo mismo: el armónico y el ridge se
mantienen porque se reajustan o evalúan su función, mientras las redes acumulan
error al realimentarse. La latencia de 400 pasos medida en el portátil es
~0,11 s; en la placa queda pendiente tras el despliegue.

La ventana se puede mover de 8 a 64 puntos y el horizonte directo llega hasta el
nativo de cada serie. La sintética tiene variantes de red para 16, 32 y 64
puntos, con 64 por defecto; en otro ancho, o con un horizonte mayor que 16, las
redes se ocultan y quedan el ridge, el armónico, el estacional y el ingenuo, que
se reajustan en cada origen. El armónico asume el período conocido de la serie y
no lo estima: si el período supuesto se aleja, el ajuste se rompe.

## Reproducir

```bash
cd tam-labs
make validate          # MNIST
make validate-series   # DNN/RNN/LSTM/GRU
cd src && go test ./... # incluye la regresión y la serie limpia
```

La regresión no tiene una referencia externa: `go test ./internal/regression`
verifica que el ajuste cerrado de la recta sea exacto, que el MLP reduzca la
pérdida, que el armónico con la frecuencia correcta quede en el piso de ruido y
que la extrapolación fuera del dominio castigue a la red de `tanh`.

Esos comandos comparan contra las referencias guardadas. Para regenerarlas hace
falta TensorFlow y el proyecto original de MNIST:

```bash
uv venv --python 3.12 py
uv pip install --python py/bin/python tensorflow==2.21.0 h5py numpy pillow scipy opencv-python-headless
py/bin/python tools/make_reference.py
py/bin/python tools/export_mnist.py --input <ruta a models> --output src/assets/mnist
py/bin/python tools/train_series.py --output src/assets/series
py/bin/python tools/series_reference.py
```
