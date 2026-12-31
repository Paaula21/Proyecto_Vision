# Consenso entre reconstrucciones 3D

El híbrido calidad3_100 obtiene 4,07 % de error medio frente al 5,05 % de multivista_cerca y el 5,77 % de la epipolar con siete vistas. Al elegir entre 27 reglas híbridas dejando fuera cada árbol, el error medio reservado es 6,04 %. Son resultados exploratorios de cuatro árboles. Ambas entradas comparten detector y se eligieron en estas mismas secuencias.

## Frutas exclusivas

Cada reconstrucción se empareja por separado con los centros oficiales mediante asignación uno a uno a ≤5 cm. La tabla compara identidades reales. [Detalle por fruit_id](hibrido_frutas.csv), donde 1 indica coincidencia y 0 ausencia.

| Árbol | Ambas | Solo anterior | Solo epipolar | Alguna | Ninguna |
|---|---:|---:|---:|---:|---:|
| Limón |158|3|5|166|28|
| Manzana |168|0|11|179|2|
| Naranja |155|6|6|167|45|
| Pera |128|1|22|151|6|
| Total |609|10|44|663|81|

El híbrido conserva las 609 comunes, 5 de las 10 exclusivas anteriores y 33 de las 44 exclusivas epipolares. Quedan fuera 16 de las 663 localizadas por al menos un método. La unión de identidades es un diagnóstico con anotaciones, no una regla utilizable en inferencia.

| Árbol | IDs exclusivos anteriores | IDs exclusivos epipolares |
|---|---|---|
| Limón |4008, 4064, 4074|4029, 4033, 4088, 4093, 4111|
| Manzana |Ninguno|2054, 2055, 2066, 2073, 2094, 2125, 2130, 2137, 2146, 2172, 2175|
| Naranja |1007, 1053, 1081, 1133, 1205, 1206|1013, 1015, 1060, 1077, 1096, 1145|
| Pera |3090|3009, 3018, 3019, 3020, 3024, 3026, 3040, 3041, 3044, 3045, 3048, 3051, 3057, 3058, 3060, 3065, 3066, 3071, 3109, 3115, 3138, 3151|

## Conteo

| Árbol | Real | Anterior | Epipolar | Híbrido | Error híbrido | Parejas anterior → híbrido |
|---|---:|---:|---:|---:|---:|---:|
| Limón |194|194|192|194|0,00 %|161 → 161|
| Manzana |181|191|198|187|3,31 %|168 → 175|
| Naranja |212|189|196|194|8,49 %|161 → 163|
| Pera |157|163|165|164|4,46 %|129 → 148|
| Total |744|737|751|739| |619 → 647|

La mejora de conteo procede de manzanas y naranjas. En peras se localizan 19 frutas adicionales pero el exceso pasa de 6 a 7. El total de 739 oculta 92 centros sin pareja y 97 frutas sin localizar.

## Reglas y selección

Se emparejan centros entre métodos uno a uno por distancia máxima de 50, 75 o 100 mm y se promedian las coordenadas de cada par. Las observaciones de círculo mínimo de RF-DETR ≥0,30 se reasignan por imagen entre todos los candidatos sin reutilizarlas. Para cada radio se ensayan nueve reglas. Se conservan siempre los pares. Para los centros sin pareja se prueba descartar todos, admitir todos, exigir 7, 9, 11 o 13 vistas o exigir al menos 6 vistas y calidad acumulada ≥3, 4 o 5. La calidad suma confianza × (1 − error normalizado²) sobre reproyecciones compatibles. El error se divide por el mayor entre 3 píxeles y 0,35 veces la raíz del área de la caja. Las reglas no consultan identidades reales.

| Regla | Error | Parejas a 5 cm | Centros sin pareja | Frutas ausentes |
|---|---:|---:|---:|---:|
| Anterior |5,05 %|619|118|125|
| Epipolar |5,77 %|653|98|91|
| Solo acuerdos a 100 mm |9,26 %|623|50|121|
| Unión a 100 mm |11,30 %|660|155|84|
| Nueve vistas a 75 mm |4,96 %|643|81|101|
| Calidad ≥3 a 50 mm |4,07 %|646|93|98|
| Calidad ≥3 a 100 mm |4,07 %|647|92|97|

La selección minimiza el error medio por árbol, desempatando por más parejas a 5 cm. Los radios de 50 y 100 mm con calidad 3 empatan en conteos. En validación se eligen calidad4_100, calidad3_75, calidad4_100 y calidad3_50 respectivamente. Los recuentos reservados son 188, 188, 185 y 164. El 4,07 % corresponde a la regla fija elegida con los cuatro árboles.

Ejecutar `python analysis/hibrido_rf.py` con las cachés, posiciones_rf.csv y epipolar_xyz.csv. [Resultados completos](hibrido_rf.csv), [coordenadas](hibrido_xyz.csv) y [predicciones con la regla fija](conteo_hibrido.json). El script compara y selecciona variantes en entrenamiento. No modifica main.py.
