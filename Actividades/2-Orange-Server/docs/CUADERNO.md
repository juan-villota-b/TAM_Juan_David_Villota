# Del cuaderno a la página

Mapa de las celdas de `TAM_11_11_2026.ipynb` a las vistas de `tam-labs`. Sirve
para saber qué se portó, qué se corrigió y qué no conviene copiar.

## MNIST

| Cuaderno | Página | Estado |
| --- | --- | --- |
| Red densa 784→64→64→10, 30 épocas | Densa 784→64→16→10, preentrenada | La página usa la arquitectura del proyecto de MNIST, no la última celda del cuaderno. Precisión 97,13 %. |
| Convolucional 32/64 filtros, 10 épocas | Convolucional 32/64, preentrenada | Precisión 98,70 %, validada contra Keras. |
| Filtros y 32 mapas de la primera convolución | `/digitos`, sección de visualización | Portado. |
| 64 mapas de la segunda convolución | `/digitos`, tercera figura | Portado en 1.5.x. |
| Título "blanco y negro a color" | — | El cuaderno no lo implementa: la celda 12 tiene `3Model.compile` y sigue usando el clasificador. No hay nada que portar. |

## Series de tiempo

| Cuaderno | Página | Estado |
| --- | --- | --- |
| Regresión lineal `y=3x+1`, `Dense(1)`, 100 épocas | `/regresion`, experimento Recta | Portado con ajuste cerrado y MLP 1→12→12→1. |
| Coseno \(f=2\) Hz, \(f_s=1000\), DNN 3×64 SELU, 400 épocas | `/regresion`, experimento Coseno | Portado con armónico de 3 coeficientes y MLP. |
| Nota "el learning rate es un hiperparámetro" | `/regresion`, botón Comparar LR | Portado: 10⁻³, 10⁻² y 10⁻¹ con curvas de pérdida. |
| Ventanas W=100, paso 20, one-step y recursivo 50 pasos | `/series`, modos directo y recursivo | Portado; la página permite hasta 400 pasos recursivos. |
| Comparación DNN/RNN/LSTM/GRU con MSE/MAE/tiempo | `/series`, tabla de comparación | Portado y ampliado con ridge, armónico, estacional, ingenuo, MASE, error/σ y latencia. |
| Señal sintética con tendencia+estacionalidad+ruido | — | No se copió: la página usa series reales y una coseno con verdad limpia. |
| `train_test_split` aleatorio | — | **No se copia**: en series de tiempo produce fuga de futuro. La página usa split cronológico. |
| RNN evaluada con `x_train_seq[:len(x_test_w_seq)]` | — | **No se copia**: es un bug; la página usa las ventanas de test correctas. |
| `3Model.compile` | — | **No se copia**: typo del cuaderno. |

## Objetivo limpio

La sintética entrena las cuatro redes contra la **coseno limpia** y reconstruye
desde la media de la ventana. El error principal se mide contra esa coseno; el
error contra la observación queda como métrica de ruido copiado. Las series
reales no tienen verdad limpia: se entrenan y evalúan contra la observación.

El reentrenamiento es offline (`tools/train_series.py --synthetic-only`) y los
pesos se exportan a TAMW. La página no entrena las redes de series.
