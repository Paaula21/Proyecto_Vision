# Diagnóstico de las 81 frutas ausentes en ambas reconstrucciones

La prioridad es mejorar la detección de porciones pequeñas y parcialmente visibles en cítricos. De las 81 ausencias comunes, 73 son cítricos y 66 tienen menos de seis coincidencias de máscara. El problema cambia respecto al diagnóstico de las 147 ausencias del círculo inicial, donde aún quedaban 75 frutas con seis o más coincidencias.

## Población y método

Se reprodujeron por separado las asignaciones de multivista_cerca y de la reconstrucción epipolar con siete vistas, verificando los 744 identificadores contra [el cruce anterior](hibrido_frutas.csv). Cada asignación maximiza las parejas a ≤5 cm y usa la distancia para desempatar. Las 81 ausentes en ambos métodos también faltan en el híbrido. Las otras 16 de las 97 ausencias híbridas son pérdidas del consenso y quedan fuera de este diagnóstico.

Por imagen se emparejan máscaras uno a uno por IoU ≥0,50, confianza ≥0,30 y anotación ≥20 píxeles, sin exigir especie. Una coincidencia ausente puede deberse a mala segmentación, competencia por la misma máscara o falta de detección. El contador emplea reproyecciones y no conoce la IoU real. La siguiente clasificación indica el primer obstáculo observable, sin atribuir causalidad exclusiva.

| Obstáculo | Limón | Manzana | Naranja | Pera | Total |
|---|---:|---:|---:|---:|---:|
| Menos de seis vistas anotadas |1|0|5|0|6|
| Al menos seis vistas anotadas y cero coincidencias |7|0|16|0|23|
| Entre una y cinco coincidencias |17|1|14|5|37|
| Seis o más, ajuste con identidad real a ≤5 cm |3|1|5|1|10|
| Seis o más, ajuste con identidad real fuera de 5 cm |0|0|5|0|5|
| **Ausentes** |**28**|**2**|**45**|**6**|**81**|

Los seis casos de visibilidad limitada tienen cero coincidencias. En total, 29 frutas no consiguen ninguna y 37 consiguen de una a cinco. Solo seis de las 81 tienen al menos seis centros de círculo coincidentes dentro de la tolerancia de reproyección del centro físico real. Se usó el máximo entre 3 píxeles y el 35 % del diámetro equivalente de caja.

## Tamaño y visibilidad

Para cada fruta se calcula el máximo de área visible entre todas sus máscaras y el número de vistas anotadas. La tabla compara medianas entre ausentes y localizadas por al menos uno de los dos métodos. El área mide píxeles visibles, no tamaño físico.

| Árbol | Ausentes / total | Área máxima mediana en px, ausentes / localizadas | Vistas medianas, ausentes / localizadas |
|---|---:|---:|---:|
| Limón |28/194|161 / 527,5|24,5 / 42,5|
| Manzana |2/181|148,5 / 470|24,5 / 53|
| Naranja |45/212|169 / 707|17 / 39|
| Pera |6/157|333,5 / 418|33,5 / 51|

### Las 45 naranjas

- 21 no tienen ninguna coincidencia y 14 solo tienen de una a cinco. En 10 no hay siquiera una coincidencia en ninguno de los tres controles de máscara. En cambio, cinco tienen menos de seis vistas anotadas. La visibilidad por sí sola no explica el déficit.
- Las 13 naranjas que nunca alcanzan 100 píxeles visibles faltan en ambas reconstrucciones. Son 1028, 1029, 1038, 1039, 1049, 1076, 1100, 1111, 1139, 1167, 1168, 1190 y 1191. Solo 1028 se localiza en alguno de los ajustes con identidad conocida.
- De las 35 con menos de seis coincidencias, solo dos llegan a seis al bajar la confianza a 0,05. Al relajar por separado la IoU a 0,30 llegan tres. Ninguna de las 45 entra al bajar el mínimo epipolar de siete a cuatro vistas. Cambiar solo el límite de evaluación a 7,5 cm incluiría siete, sin alterar ninguna predicción.
- Las diez restantes tienen de seis a diez coincidencias. Con identidad conocida se localizan 1010, 1032, 1161, 1164 y 1180. Para 1011, 1120, 1126, 1131 y 1146 el error es de 51 a 89 mm y el ángulo máximo útil de 17° a 49°. Conviene revisar el sesgo hacia la parte visible del fruto y la incertidumbre de profundidad. Estas medidas no permiten aislar una sola causa.

## Controles con información privilegiada

Se reúnen por identidad real las detecciones emparejadas y se ajusta un punto a los centros de círculo mediante mínimos cuadrados y reproyección robusta. Se requieren al menos tres imágenes y un par de rayos entre 5° y 175°. El ajuste no usa el centro real para optimizar, solo para evaluar. Cada variante recalcula las correspondencias. La última columna es la unión de identidades acertadas y no se puede seleccionar en inferencia sin conocer la verdad.

| Árbol | Base 0,30 / IoU 0,50 | Confianza 0,05 / IoU 0,50 | Confianza 0,30 / IoU 0,30 | Algún control ≤5 cm |
|---|---:|---:|---:|---:|
| Limón |10|14|12|16|
| Manzana |2|2|2|2|
| Naranja |8|11|11|14|
| Pera |3|6|4|6|
| Total |23|33|29|38|

De las 23 de base, 13 se reconstruyen con solo tres a cinco coincidencias. Entre los tres controles aparecen 38 frutas, incluidas 14 naranjas. Quedan 43 fuera de todos ellos, 31 de ellas naranjas. Ni las 38 son una mejora garantizada ni las 43 son un límite teórico. La IoU solo está disponible con anotaciones.

## Prioridades

1. **Naranja.** Comparar recortes de mayor escala en las vistas de las frutas pequeñas con las detecciones ya disponibles. Medir cobertura por área y fruta, duplicados, error de conteo y coste. Los nueve recortes actuales ya están incluidos en RF-DETR. Una prueba con recortes nuevos requiere nueva inferencia. Usar las etiquetas para diagnóstico y evitar que el selector de recortes dependa de ellas al evaluar.
2. **Limón y pera.** Probar respaldo débil selectivo para centros geométricamente coherentes. Siete limones y dos peras adicionales alcanzan seis coincidencias con confianza 0,05. Medir el coste en falsos positivos antes de incorporarlos.
3. **Asociación.** Examinar los 23 casos que el ajuste de referencia localiza con identidad real, incluidos ambos casos de manzana. Probar triangulación con tres a cinco apoyos bien separados y control estricto de duplicados. Exigir evidencia para sustituir o añadir un centro. El híbrido ya sobrecuenta manzanas y peras y acierta el total de limones.

## Reproducción

Ejecutar `python analysis/diagnostico_81.py` desde la raíz tras generar los datos de `analysis/hibrido_rf.py`. Se requieren la caché RF-DETR, los cuatro archivos .npz híbridos y epipolar_xyz.csv. [CSV por identidad](diagnostico_81.csv). hits, weak y partial son los recuentos de coincidencias de los tres controles. oracle_mm, weak_mm y partial_mm son las distancias 3D respectivas. Un campo vacío indica ajuste no disponible. previous_mm y epipolar_mm son distancias al centro más cercano sin exclusividad. matched75 y epipolar4 recalculan asignación uno a uno. El diagnóstico no modifica las predicciones.
