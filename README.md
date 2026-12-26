## Parte 2 · Conteo multivista

[Guía de la parte 2](analysis/parte2.md) · Resultados, experimentos, ejecución de `main.py count`, pruebas y próximos pasos.

# Preparación del entorno

Instala Python 3.12 y ejecuta los comandos correspondientes desde la raíz del proyecto.
Descarga las imágenes de entrenamiento del Campus Virtual y colócalas en `fruits_part1/train/images/`.

## Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Si PowerShell no permite activar el entorno, instala las dependencias directamente con:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Si la creación del entorno falla porque falta `venv`, instala el paquete correspondiente a Python 3.12 para tu distribución.

## Análisis de los datos

Desde la raíz del proyecto y con el entorno preparado, ejecuta:

```bash
python analysis/make_analysis.py
```

El comando regenera las métricas en `analysis/metrics.json` y las figuras en `analysis/figures/`.

## Entrenamiento del modelo

Desde la raíz del proyecto y con el entorno preparado, genera primero las divisiones de los datos:

```bash
python splits/make_split.py
```

Después, inicia una prueba de entrenamiento con el fold 0 y una época en CPU:

```bash
python train.py --data fruits_part1/train --splits splits --fold 0 --output .scratch/entrenamiento_fold_0 --device cpu --epochs 1
```
Se usa 1 época ya que el proceso es muy largo, pero se deben usar más.
La carpeta indicada en `--output` debe ser nueva. Para otra prueba, cambia su nombre; si dispones de una GPU CUDA, puedes cambiar `--device cpu` por `--device cuda`.

# Información relevante
## Época
Una época significa que el entrenamiento ha recorrido una vez todas las imágenes de entrenamiento del fold.

## Evaluación del detector

Después de tener los pesos locales, el detector se puede evaluar con las
imágenes de entrenamiento y validación del fold. El script ejecuta inferencia
una sola vez, aplica el evaluador oficial a ambos conjuntos, clasifica errores
y genera visualizaciones de predicciones y anotaciones reales:

```bash
python analysis/evaluate_detector.py \
  --fold 0 \
  --data fruits_part1/train \
  --splits splits \
  --weights .artifacts/inference/detector.pth \
  --output .artifacts/evaluation/fold_0 \
  --device cpu
```

El resultado queda en `.artifacts/evaluation/fold_0/`, que está excluido de
Git. `report.md` compara entrenamiento y validación; la métrica principal para
valorar si se encuentran frutas es `AP_agnostic`, porque en cada fold la
especie del árbol de validación queda fuera del entrenamiento. La evaluación es
de solo lectura y no modifica los pesos.

## Resultado disponible: fold 0, 10 épocas

Los artefactos locales del entrenamiento están en
`.artifacts/training/fold_0_10ep/`: `detector.pth`, su `config.json` y las
`predictions.json` de las 200 imágenes. Las métricas, el informe, los errores y
las visualizaciones están en `.artifacts/evaluation/fold_0_10ep/`. Ambos
directorios están excluidos de Git. Una copia de las métricas, la configuración,
el informe y el diagnóstico de errores está versionada en
`analysis/results/fold_0_10ep/` para poder revisar el resultado en GitHub.

| Métrica | Entrenamiento (150 imágenes) | Validación (50 imágenes) |
|---|---:|---:|
| AP | 0,1422 | 0,0000 |
| AP50 | 0,3230 | 0,0000 |
| AP75 | 0,1101 | 0,0000 |
| AP_agnostic | 0,1607 | 0,2455 |

La validación contiene manzanas, una especie ausente del entrenamiento de este
fold. Por ello, el AP de clasificación es 0 y `AP_agnostic` describe mejor la
detección de frutas. Estos resultados corresponden solo al fold 0 y no son una
estimación del rendimiento en todas las especies. La configuración completa y
los valores sin redondear están en los archivos JSON de
`analysis/results/fold_0_10ep/`.

Para generar nuevas predicciones con este checkpoint, indica explícitamente
`--weights .artifacts/training/fold_0_10ep/detector.pth` a `main.py detect`.
Las predicciones incluidas se generaron con la corrección de RLE de la PR #24,
ya integrada en `main`.
