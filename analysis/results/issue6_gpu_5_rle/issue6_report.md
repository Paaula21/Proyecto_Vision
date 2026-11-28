# Issue #6 — análisis de experimentos y errores

**Estado: completo.** Se han evaluado los cuatro folds LOTO.

La selección usa la media de `AP_agnostic` en los folds disponibles. `AP75` y la proporción de máscaras imprecisas sirven como desempate.

Folds evaluados: 0, 1, 2, 3. Imágenes por fold: todas las de validación.

## Configuración recomendada: `0.05`

| Umbral | AP agnóstico medio | AP75 medio | AP pequeño medio | Folds |
|---:|---:|---:|---:|---:|
| 0.05 | 0.1397 | 0.0000 | 0.0000 | 4 |
| 0.25 | 0.1373 | 0.0000 | 0.0000 | 4 |
| 0.5 | 0.1309 | 0.0000 | 0.0000 | 4 |

## Errores diagnósticos agregados

| Umbral | FP | FN | especie | máscaras imprecisas | pequeños FN |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 15252 | 6995 | 4081 | 2150 | 6900 |
| 0.25 | 4984 | 7226 | 3850 | 1934 | 7120 |
| 0.5 | 1614 | 7605 | 3471 | 1620 | 7477 |

La especie excluida se conserva como condición de interpretación de cada fold: manzana, pera, naranja y limón, respectivamente. Las métricas por especie no se usan para seleccionar el umbral.

## Tiempo de ejecución

Duración de esta ejecución: 239.9 s.

| Fold | Imágenes | Entrenamiento (s) | Inferencia (s) | Evaluación y visualización (s) |
|---:|---:|---:|---:|---:|
| 0 | 50 | 0.0 | 42.4 | 11.6 |
| 1 | 50 | 0.0 | 60.2 | 14.0 |
| 2 | 50 | 0.0 | 52.9 | 8.3 |
| 3 | 50 | 0.0 | 41.3 | 7.7 |
