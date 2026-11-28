# Issue #6 — corrección y tiempos del análisis LOTO

## Ejecución original en GPU

El informe de la ejecución de cinco épocas en una GTX 1060 de 6 GB registra unas
**3 h 18 min** en total. El entrenamiento de los cuatro folds ocupó unos 31 min.
La inferencia y la evaluación sumaron unas 2 h 45 min.

| Fold | Especie excluida | Entrenamiento | Inferencia y evaluación |
|---:|---|---:|---:|
| 0 | Manzana | 7 min 45 s | ~35 min |
| 1 | Pera | 7 min 47 s | ~44 min |
| 2 | Naranja | 7 min 59 s | ~49 min |
| 3 | Limón | 7 min 53 s | ~36 min |

En la medición original del fold 0, el modelo tardó unos 0,23 s por imagen en
CUDA. Codificar sus aproximadamente 115 máscaras recorriendo los píxeles en
Python llevó 10,3 s. La misma codificación con `pycocotools` llevó unos 0,2 s.
Además, cada fold procesó las 200 imágenes del dataset aunque la evaluación
solo utilizaba las 50 de validación. Eso elevó el trabajo de 200 a 800
inferencias para los cuatro folds.

Las métricas anteriores quedan invalidadas. El codificador desplazaba ciertos
caracteres del RLE y generaba máscaras que el decodificador oficial no podía
leer correctamente. La recomendación anterior de umbral queda invalidada por
el mismo motivo.

## Corrección y comprobación

- La inferencia codifica las máscaras con `pycocotools`. En una prueba local
  con 115 máscaras sintéticas de 1280 × 960, el tiempo de codificación bajó
  de 6,65 s a 0,22 s, unas 30 veces más rápido para esa muestra.
- El análisis selecciona las 50 imágenes de validación antes de llamar al
  detector. Cada fold genera predicciones una vez y las usa para evaluar los
  umbrales 0,05, 0,25 y 0,50. Con `--image-limit`, la evaluación usa esa misma
  selección de imágenes.
- La evaluación usa el cálculo oficial de solapamiento de máscaras. La
  implementación anterior también podía calcular mal el solapamiento
  incluso con RLE válidos.
- Una prueba en CPU con dos imágenes reales y un checkpoint anterior del
  fold 0 tardó 19,8 s, con 18,4 s de inferencia y 1,2 s de evaluación de los
  tres umbrales. Las máscaras se decodificaron correctamente y se obtuvo un
  AP agnóstico de 0,1485 a umbral 0,05. Es un resultado provisional de esa
  muestra.

## Reevaluación de los cuatro checkpoints en CUDA

Según el informe de la ejecución en la GTX 1060 de 6 GB, el commit
`c1e2611` evaluó los cuatro checkpoints de cinco épocas en **239,9 s**.
Frente a las ~2 h 45 min de inferencia y evaluación originales, es una
reevaluación unas **41 veces más rápida**. Se reutilizaron los cuatro pesos,
se evaluaron 50 imágenes por fold y se decodificaron las 26 855 máscaras
predichas sin errores.

| Fold | Especie excluida | Inferencia | Evaluación | AP agnóstico a 0,05 |
|---:|---|---:|---:|---:|
| 0 | Manzana | 42,4 s | 11,6 s | 0,222 |
| 1 | Pera | 60,2 s | 14,0 s | 0,073 |
| 2 | Naranja | 52,9 s | 8,3 s | 0,139 |
| 3 | Limón | 41,3 s | 7,7 s | 0,125 |

| Umbral | AP | AP50 | AP75 | AP agnóstico | AP pequeño |
|---:|---:|---:|---:|---:|---:|
| 0,05 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0,1397 ± 0,0537 | 0 ± 0 |
| 0,25 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0,1373 ± 0,0522 | 0 ± 0 |
| 0,50 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0,1309 ± 0,0506 | 0 ± 0 |

Las métricas muestran la media y la desviación estándar de los cuatro folds.
Cada fold evalúa una especie ausente del entrenamiento. En esta ejecución, las
métricas que exigen acertar la especie dieron cero. El AP agnóstico mide la
capacidad de localizar y segmentar fruta sin exigir la etiqueta de especie.
El umbral 0,05 obtuvo la mayor media, con una diferencia de solo 0,0024 respecto
a 0,25. A 0,05, 6 900 de los 6 995 falsos negativos del diagnóstico fueron
frutas pequeñas.

Los resultados exportados están en [métricas agregadas](results/issue6_gpu_5_rle/aggregate_metrics.json),
[umbral recomendado](results/issue6_gpu_5_rle/recommendation.json) e
[informe generado](results/issue6_gpu_5_rle/issue6_report.md). En el JSON,
`null` representa una métrica agregada indefinida (`NaN` en la salida original).

Para reproducir la ejecución desde el commit `c1e2611`, usa los mismos
checkpoints en el ordenador con CUDA y una carpeta de salida nueva.

```bash
python -m analysis.run_issue6_analysis \
  --weights-root .artifacts/issue6_gpu_5_stable \
  --output .artifacts/issue6_gpu_5_rle \
  --device cuda --skip-visualizations
```

El informe generado en la carpeta de salida registra los tiempos medidos por
fold.
