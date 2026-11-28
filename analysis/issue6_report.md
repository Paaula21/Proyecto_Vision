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

## Reevaluación de los cuatro checkpoints

Los checkpoints de cinco épocas pueden reutilizarse. En la máquina con CUDA,
genera las predicciones corregidas y las métricas en una carpeta nueva.

```bash
python -m analysis.run_issue6_analysis \
  --weights-root .artifacts/issue6_gpu_5_stable \
  --output .artifacts/issue6_gpu_5_rle \
  --device cuda --skip-visualizations
```

El informe generado en la carpeta de salida registra los tiempos medidos por
fold. A partir de los tiempos por imagen de la prueba original, la estimación
para el modelo y la codificación es de unos 22 s por fold. Queda pendiente
medir en la GTX 1060 la carga de pesos, las transferencias y la evaluación,
además de obtener las métricas finales de los cuatro folds.
