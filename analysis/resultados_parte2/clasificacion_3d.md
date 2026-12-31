# Clasificación de candidatos 3D con validación por árbol

Mantener el híbrido como referencia de conteo. Gradient Boosting obtiene el menor error entre los clasificadores (6,07 %), frente al 4,07 % observado del híbrido fijo. La selección de la regla híbrida dejando fuera un árbol cada vez había dado 6,04 %. La diferencia de 0,03 puntos entre los dos procedimientos de selección es demasiado pequeña para declarar una ventaja con cuatro árboles.

## Resultados en los árboles reservados

| Árbol | Real | Híbrido fijo | Logística | Random Forest | Gradient Boosting | Error de Gradient Boosting |
|---|---:|---:|---:|---:|---:|---:|
| Limón |194|194|182|182|181|6,70 %|
| Manzana |181|187|192|184|188|3,87 %|
| Naranja |212|194|183|190|187|11,79 %|
| Pera |157|164|165|172|160|1,91 %|
| Error medio | |4,07 %|7,76 %|6,94 %|6,07 %| |

Las columnas de los clasificadores usan umbrales elegidos dentro de cada partición. Se aplica la fórmula de count_error a las cuatro categorías y se promedian árboles con igual peso. La especie procede del voto RF-DETR y es correcta en los cuatro casos.

| Regla | Error | Localizadas ≤5 cm | Centros sin pareja | Frutas ausentes | Retirados / añadidos al híbrido |
|---|---:|---:|---:|---:|---:|
| Híbrido fijo |4,07 %|647|92|97|0 / 0|
| Logística 0,50 |8,15 %|625|54|119|65 / 5|
| Logística ajustada |7,76 %|640|82|104|36 / 19|
| Random Forest 0,50 |10,64 %|623|39|121|84 / 7|
| Random Forest ajustado |6,94 %|646|82|98|33 / 22|
| Gradient Boosting 0,50 |8,47 %|629|47|115|74 / 11|
| Gradient Boosting ajustado |6,07 %|641|75|103|39 / 16|

El umbral 0,50 subestima los cuatro árboles con los tres clasificadores. Gradient Boosting ajustado elimina 17 centros sin pareja en términos netos y pierde seis coincidencias. Su mayor problema son los cítricos, con 13 limones y 25 naranjas de déficit. Random Forest ajustado conserva más coincidencias, pero sobrecuenta 15 peras. El objetivo del clasificador es distinguir centros próximos a frutas reales. El error de conteo también depende de las frutas que no aparecen en los candidatos.

## Protocolo

Se conservan los 739 centros del [híbrido fijo](hibrido_rf.md) y se añaden 586 centros del [volumen](volumen_rf.md) con confianza desde 0,05 a más de 5 cm del híbrido. De 1325 candidatos, 673 se etiquetan como positivos mediante asignación 3D uno a uno a ≤5 cm. La selección final se vuelve a emparejar para medir localización. Las 71 frutas sin pareja en el conjunto completo limitan la cobertura espacial de cualquier filtro que solo elimine candidatos.

Se calculan 18 atributos sin usar las anotaciones. Incluyen procedencia, distancias a vecinos y a las otras reconstrucciones, intensidad de ambos mapas volumétricos, vistas, confianza, error de reproyección, calidad acumulada y diversidad angular con umbrales 0,05 y 0,30. La evidencia se calcula por candidato, por lo que varios pueden compartir observaciones. No se incluyen especie, coordenadas absolutas, identificador de árbol, recuento real ni distancia a centros oficiales como entradas del modelo.

Se reserva cada vez una secuencia completa. En las otras tres, cada árbol se predice entrenando con los dos restantes. Se elige el corte entre 0,05 y 0,95 en pasos de 0,05 que minimiza el error medio interno, desempatando por proximidad a 0,50. Se vuelve a entrenar en los tres árboles y se evalúa el reservado una vez por regla. Las predicciones externas no intervienen en el ajuste de los cortes.

| Modelo | Umbrales para limón, manzana, naranja y pera | AP media de candidatos | F1 medio ajustado |
|---|---|---:|---:|
| Logística estandarizada |0,35 / 0,25 / 0,40 / 0,30|0,969|0,916|
| Random Forest |0,35 / 0,40 / 0,40 / 0,30|0,986|0,922|
| Gradient Boosting |0,35 / 0,35 / 0,30 / 0,30|0,985|0,921|

Los umbrales son resultados de las particiones, no reglas por especie para inferencia. AP y F1 se calculan sobre etiquetas binarias de candidatos, no sobre máscaras. Los modelos y el escalado se ajustaron sin usar el árbol reservado. El generador de candidatos se fijó después de experimentos previos en estos mismos cuatro árboles. La comparación es exploratoria y no sustituye una evaluación independiente del sistema completo.

## Reproducción

Con el entorno de análisis y las cachés del híbrido y volumen, instalar scikit-learn==1.10.0 y ejecutar python analysis/clasificacion_3d.py. La logística usa StandardScaler y regularización predeterminada. Random Forest usa 300 árboles y un mínimo de cinco muestras por hoja. Gradient Boosting usa 100 etapas, profundidad dos y tasa 0,05. Semilla 42 para los ensambles.

[Métricas por árbol](clasificacion_3d.csv) · [Probabilidades fuera de entrenamiento de los 1325 candidatos](probabilidades_3d.csv). Se reprodujeron los 28 recuentos desde las probabilidades exportadas y se verificó la misma tabla de métricas en una segunda ejecución. No se modifica el contador.
