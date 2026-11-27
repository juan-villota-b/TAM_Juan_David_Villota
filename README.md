# Teoría de Aprendizaje de Máquina — 2026-2

Soluciones de talleres, parciales y actividades del curso.

## Estructura

```text
Actividades/      Actividades de clase
  1-Mnist/        Proyecto Python: dos modelos MNIST + servidor local
  2-Orange-Server/  Port a Go + Docker + series de tiempo, en la Orange Pi
Parciales/        Parciales: enunciado y solución
Talleres/         Talleres: enunciado y solución
```

## Reproducir

Cada entregable es independiente: no existe un entorno único para todo el repo.
Cada carpeta se reproduce por separado.

> Requisito: **Python 3.12** (TensorFlow todavía no publica ruedas para 3.14). Si
> no está instalado, `uv python install 3.12` lo descarga; cada proyecto fija esa
> versión.

### Actividades/1-Mnist (proyecto Python)

Con [uv](https://docs.astral.sh/uv/) (recomendado):

```bash
cd Actividades/1-Mnist
uv sync                 # crea .venv con Python 3.12 (TF no soporta 3.14)
uv run mnist-serve      # http://127.0.0.1:5000
uv run pytest           # 18 tests
```

Con `venv` + `pip` (versiones fijadas en `requirements.txt`):

```bash
cd Actividades/1-Mnist
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mnist-serve
```

El detalle de la aplicación, el entrenamiento local y el entrenamiento en Kaggle
se encuentran en [Actividades/1-Mnist/README.md](Actividades/1-Mnist/README.md).

### Actividades/2-Orange-Server (port a Go)

El mismo clasificador de MNIST, reescrito como un binario de Go con los pesos
embebidos, más un banco de pruebas de series de tiempo. Corre en Docker sobre la
Orange Pi 4A y se publica por Caddy.

```bash
cd Actividades/2-Orange-Server/tam-labs
make build      # binario para esta máquina
make run        # http://127.0.0.1:8003
make arm64      # binario estático para la placa
make validate   # comparación contra las referencias de TensorFlow
```

El detalle, la arquitectura, la validación y el despliegue están en
[Actividades/2-Orange-Server/README.md](Actividades/2-Orange-Server/README.md).

### Cuadernos (Talleres y Parciales)

Los cuadernos usan NumPy, Matplotlib, scikit-learn, PyTorch/torchvision y Jupyter:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install jupyterlab numpy matplotlib scikit-learn torch torchvision
jupyter lab
```

Sin GPU se recomienda la rueda CPU de PyTorch (mucho más liviana):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

El `.ipynb` de la carpeta del taller o parcial se abre en Jupyter y las celdas se
ejecutan en orden. Los enunciados originales no se versionan (viven en `.ref/`).

### Verificación

- Proyecto Python: `cd Actividades/1-Mnist && uv run pytest` (18 tests).
- Port a Go: `cd Actividades/2-Orange-Server/tam-labs && make validate`
  (requiere las referencias de `ref/`, ver `docs/VALIDACION.md`).
- Cuadernos: ejecutar las celdas y comparar con las salidas guardadas.
