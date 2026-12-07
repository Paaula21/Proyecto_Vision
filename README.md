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


## Experimentos de competición y modelo final

El [registro completo](analysis/experimentos_g3_final.md) reúne escala, calibración, comparación de épocas, piloto RF-DETR y entrenamiento final con las 200 fotos. Incluye métricas, evidencias en Drive y limitaciones de evaluación.

Para el modelo RF-DETR elegido, usa [g3_rfdetr_final_200.ipynb](colab_vision/g3_rfdetr_final_200.ipynb); su generador `python colab_vision/preparar_final_rfdetr.py` produce el cuaderno y el ZIP de código. La entrada RF-DETR del paquete generado es distinta del main.py de Mask R-CNN de esta raíz. Las métricas finales sobre las 200 fotos son de entrenamiento, no del test oculto.

El [plan anterior](analysis/plan_competicion.md) conserva las recetas y los cuadernos de desarrollo.

## Validación principal con las 200 fotos del profesor

Las fotos anotadas del profesor están en `fruits_part1/train/images`. Los
dos checkpoints entrenados con `--all-data` ya vieron estas fotos. Para
validar con ellas, el flujo reserva un árbol completo, entrena las dos
recetas en los otros tres y aplica la foto completa y la misma fusión de
recortes a los mismos ID reservados. Repite el proceso con los cuatro
árboles. La métrica principal es AP de máscara agnóstico a especie,
porque el árbol reservado también es la única fuente de su especie en
estas 200 fotos.

```bash
python splits/make_split.py
python -m analysis.validacion_profesor --train --device cuda \
  --output .artifacts/validacion_profesor
```

En Colab, usa el [cuaderno de validación](colab_vision/g3_validacion_profesor.ipynb) con el ZIP de código de la misma ejecución.

Por defecto se entrenan cinco épocas por receta y árbol. El informe
`comparacion_profesor.json` contiene métricas por árbol y la media de AP
agnóstico. Para una prueba corta puede usarse `--folds 0`; sus métricas
solo describen el árbol de manzana. Los refuerzos generados con IA quedan
como material auxiliar de inspección, fuera de este informe. El test
oficial de ranking se ejecuta en el conjunto oculto del profesor.

## Validación auxiliar con otras imágenes

La [investigación de mejoras](analysis/investigacion_mejoras.md) explica qué
medir y qué experimentos priorizar. El flujo de validación reutiliza el evaluador
del Starter Kit y los dos pesos de Colab.

1. Preparar las fotos a 1280 × 960 y generar un manifiesto con un ID estable por
   foto. El ZIP de origen se conserva.

   ```bash
   python -m analysis.validacion_externa prepare \
     --zip 'frutas_validación.zip' --output .artifacts/validacion_externa
   ```

2. Anotar primero `piloto.zip` en CVAT con las clases `orange`, `apple`, `pear`
   y `lemon`. Marcar cada fruta en una sola instancia de máscara, con todas sus
   partes visibles y sin hojas ni tallos. Revisar también las frutas cortadas
   por la imagen y los fragmentos. Exportar como COCO, extraer el JSON y pasarlo
   al importador. El importador recalcula área, caja y `iscrowd` en píxeles de
   evaluación. Para el lote completo, usar todas las PNG de `images/` y quitar
   `--pilot` al importar. La exportación debe contener exactamente las fotos de
   ese lote.

   ```bash
   python -m analysis.validacion_externa import-coco \
     --dataset .artifacts/validacion_externa \
     --coco /ruta/instances_default.json --pilot
   ```

3. Completar `manifest.csv`. Poner `reviewed=1` después de revisar las máscaras
   de cada foto. Para el lote externo, usar el mismo `tree_id` en todas las
   vistas de un árbol, anotar la sesión cuando se conozca y poner
   `independent=1` al confirmar que ese árbol es distinto de los de
   entrenamiento. Los nombres de archivo del detector son neutrales. La
   columna `source` permite localizar el original.

4. Ejecutar desde la raíz del código en Colab con GPU. Usar las carpetas
   `g3_960_a16_ep5` y `g3_960_a16_recortes_ep5` del Drive, con su
   `config.json` junto a cada `detector.pth`. Para comprobar primero el piloto,
   añadir `--pilot`. Para incluir el experimento que conserva las detecciones
   pequeñas de la foto completa, añadir `--compare-union`.

   ```bash
   runs="/content/drive/MyDrive/colab_vision/resultados"
   python -m analysis.validacion_externa compare --device cuda \
     --dataset .artifacts/validacion_externa \
     --completo "$runs/g3_960_a16_ep5/detector.pth" \
     --mixto "$runs/g3_960_a16_recortes_ep5/detector.pth" \
     --output .artifacts/comparacion_externa
   ```

   `comparacion.json` incluye el AP para las mismas fotos, un diagnóstico de
   errores sobre las 100 detecciones de mayor puntuación por imagen, métricas
   por árbol, tiempo medido y memoria CUDA reservada. La estimación para 200
   fotos debe verificarse en el hardware de entrega.

El modo reproducible del piloto es `main.py detect --tiling legacy`.
`--tiling union` añade la fusión alternativa. Cuando se elija una variante,
empaquetar los pesos en `weights/detector.pth` con su `config.json`. Si gana
una variante con recortes, añadir `weights/inference.json` con
`{"tiling": "legacy"}` o `{"tiling": "union"}` para activar esa variante al
ejecutar el comando oficial. Comprobar el paquete con `check_submission.py`.

Cuando haya validación externa revisada, el entrenador de Colab en
`colab_vision/team_g3_recortes/team_g3/train.py` admite
`--epochs 12 --keep-epochs 5 8 12`. Los checkpoints se guardan en
`checkpoints/epoch_NNN/` con su configuración y el estado del optimizador.

## Comparar la fusión de fruta pequeña

El [cuaderno de comparación](colab_vision/g3_comparar_fusion.ipynb) reutiliza
los pesos de fotos completas de `g3_validacion_profesor_ep5`. Procesa una
vez cada foto y sus cuatro recortes. La variante `preserve-small` añade
las máscaras pequeñas de la foto completa a la misma supresión de
duplicados de `legacy`. Ambos modos mantienen el filtro de recortes
cubiertos por una máscara grande y el máximo de 300 detecciones.

El informe `comparacion_fusion.json` elige la variante nueva si mejora
el AP agnóstico medio en al menos 0,003, sube el AP de fruta pequeña y
gana en tres de cuatro árboles. El último bloque prueba el detector con
conexiones de Python bloqueadas y produce `entrega/team_g3.zip` si
la prueba y la estimación de recursos en la T4 pasan. La estimación
de tiempo extrapola una muestra de 10 imágenes al tamaño del test.
