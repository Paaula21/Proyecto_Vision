# Triangulación 3D · Cuatro secuencias

Con las mismas 25.939 detecciones de RF-DETR a confianza ≥0,30, el error medio por árbol baja del 243,55 % con seguimiento 2D al **12,18 %** con triangulación. La referencia de máximo por imagen da 57,90 %. Los tres métodos aciertan las cuatro especies por voto. Evaluación exploratoria en entrenamiento sin ajustar factores a los totales.

## Validación de geometría

Se proyectaron los centros de fruits.json en las vistas anotadas con al menos 20 píxeles. Con identidad conocida se eligió por fruta el par de rayos con mayor seno del ángulo entre 5° y 175°. El ajuste lineal por mínimos cuadrados pasó la tolerancia de 0,01 mm en todos los pares ensayados. Se exigió profundidad positiva.

| Árbol | Pares ensayados / frutas | Máximo error en mm |
|---|---:|---:|
| Limón |193/194|0,00452|
| Manzana |181/181|0,00457|
| Naranja |209/212|0,00553|
| Pera |157/157|0,00460|

Cuatro frutas no tenían un par válido. Este control comprueba las matrices y la triangulación, sin evaluar la asociación.

## Asociación sin identidades

| Árbol | Real | 3D con proyecciones exactas | 3D con cajas anotadas | RF máximo | RF 2D | RF 3D | Error RF 3D |
|---|---:|---:|---:|---:|---:|---:|---:|
| Limón |194|193|204|69|476|199|2,58 %|
| Manzana |181|181|194|100|927|220|21,55 %|
| Naranja |212|202|207|74|512|199|6,13 %|
| Pera |157|155|174|67|589|186|18,47 %|
| Total |744|731|779|310|2504|804| |
| count_error | |1,63 %|6,38 %|57,90 %|243,55 %|12,18 %| |

Se calcula la media de la suma de diferencias absolutas por especie dividida por el total real de cada árbol. Las referencias 2D se recalcularon con RF-DETR. En el control exacto se conservan los tamaños de las cajas anotadas y se cambia su centro por el proyectado. La prueba con anotaciones usa centros de cajas visibles. En RF se extrae cada caja de la máscara COCO y solo se consultan los centros reales después de reconstruir, para evaluar.

## Método

1. Crear las trayectorias 2D de la prueba anterior. Probar hasta 32 pares por trayectoria, con al menos 5° de separación respecto a rayos paralelos o antiparalelos. Tomar el punto medio entre los puntos más cercanos de ambos rayos. Elegir por número de apoyos y después por error mediano normalizado.
2. Reproyectar en las 120 vistas, incluidos los dos extremos. Buscar el centro de caja más próximo dentro de la tolerancia máxima entre 3 píxeles y 0,35 veces la raíz del área de la caja.
3. Priorizar candidatos con más apoyos, exigir al menos tres libres y el 60 % de sus apoyos libres. Descartar candidatos a menos de 3,5 cm de un centro aceptado. Es una heurística inicial que puede descartar vecinos reales. Refinar con pérdida soft_l1 sobre los residuos de reproyección.
4. Reasignar uno a uno por imagen con coste de ausencia 1. Exigir tres vistas y al menos un par angularmente válido. No se rescatan observaciones aisladas.

## Localización y errores compensados

Como diagnóstico adicional, emparejar centros predichos y reales uno a uno a distancia ≤5 cm. Ese radio no forma parte de la puntuación oficial.

| Árbol RF | Coincidencias | Centros sin pareja | Frutas sin pareja | Mediana de distancia en mm entre pares |
|---|---:|---:|---:|---:|
| Limón |160|39|34|9,59|
| Manzana |161|59|20|9,93|
| Naranja |154|45|58|12,06|
| Pera |117|69|40|11,65|
| Total |592|212|152| |

Cuentan con pareja 731 de 731 centros exactos y 711 de 779 obtenidos con cajas anotadas. En RF el exceso neto de 60 oculta 212 centros sin pareja y 152 frutas sin pareja. Un centro mal localizado puede contribuir a ambos grupos. Conviene estudiar primero la estabilidad de los centros de manzanas y peras al retirar vistas y revisar las naranjas sin tres apoyos. Validar cualquier ajuste dejando fuera un árbol por turno.

## Reproducción

Desde la raíz, con la caché de [RF-DETR](rfdetr.md) disponible:

~~~powershell
python analysis/triangulacion_parte2.py validate
python analysis/triangulacion_parte2.py exact gt rf
~~~

El seguimiento y la reconstrucción RF tardaron 2,99 s en CPU, excluidas lectura, conversión de máscaras, voto, evaluación e inferencia. Es un experimento de análisis, pendiente de integrar en main.py. [Predicciones](conteo_3d_rf.json), [proyecciones exactas](triangulacion_exact.json), [anotaciones](triangulacion_gt.json) y [RF-DETR](triangulacion_rf.json).
