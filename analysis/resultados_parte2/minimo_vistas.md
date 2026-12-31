# Mínimo de vistas por centro 3D

Cinco vistas ofrecen el menor error observado (6,98 %). La selección del umbral dejando fuera un árbol cada vez obtiene un 8,81 %. Mantener cinco como candidato para la siguiente comparación y tres como referencia reproducible.

## Experimento

Ejecutar `python analysis/minimo_vistas.py` desde la raíz con la caché RF-DETR. Se reutilizan las 480 imágenes, confianza ≥0,30, voto de especie y geometría de la [referencia](triangulacion.md). Solo cambia el mínimo de fotogramas distintos tras la asignación final uno a uno. La generación y el refinamiento de candidatos siguen requiriendo tres vistas. Probar dos exigiría cambiar esas etapas. Cada secuencia se reconstruye una vez antes de aplicar los diez cortes. La ejecución directa con min_views=5 reprodujo los cuatro recuentos del barrido.

| Vistas | Limón (194) | Manzana (181) | Naranja (212) | Pera (157) | Error medio | Centros sin pareja | Frutas sin pareja |
|---:|---:|---:|---:|---:|---:|---:|---:|
|3|199|220|199|186|12,18 %|212|152|
|4|194|212|194|172|8,79 %|181|153|
|**5**|**190**|**201**|**186**|**161**|**6,98 %**|147|153|
|6|185|189|180|150|7,15 %|114|154|
|7|177|181|177|144|8,39 %|92|157|
|8|165|180|168|131|13,20 %|67|167|
|9|157|171|162|124|17,30 %|47|177|
|10|154|170|154|117|19,88 %|35|184|
|11|150|165|151|110|22,56 %|28|196|
|12|140|162|147|105|25,53 %|22|212|

El error medio da el mismo peso a cada árbol. Las parejas se recalculan por asignación uno a uno a distancia ≤5 cm y solo se usan para diagnóstico. [Datos por árbol y umbral](minimo_vistas.csv).

Pasar de tres a cinco reduce en 65 los centros sin pareja y en uno las coincidencias (592 a 591). En naranjas el déficit aumenta de 13 a 26. El total de 738 frente a 744 oculta diferencias de −4, +20, −26 y +4. Con seis vistas hay menos centros sin pareja y se conserva casi la misma cantidad de coincidencias (590), pero aumenta el déficit de naranjas y peras.

## Validación por árbol

En cada ronda se elige el mínimo con menor error medio entre los otros tres árboles. En empate se prefiere el menor umbral.

| Árbol reservado | Mínimo elegido | Recuento | Error |
|---|---:|---:|---:|
| Limón |6|185|4,64 %|
| Manzana |5|201|11,05 %|
| Naranja |6|180|15,09 %|
| Pera |6|150|4,46 %|

El 8,81 % estima el rendimiento del procedimiento de selección, no el de un mínimo fijo. Con un árbol por especie la ventaja de cinco frente a seis (0,17 puntos) es incierta. Para el próximo experimento conviene comparar ambos al recuperar centros de pocas vistas con evidencia geométrica fuerte.
