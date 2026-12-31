# Estimación del centro de la fruta en RF-DETR

El círculo mínimo envolvente obtiene la menor distancia mediana al centro físico proyectado en los cuatro árboles. Con seis vistas, el error de conteo observado es 6,20 %, frente a 6,32 % para la caja con cinco vistas. La diferencia es de 0,12 puntos porcentuales y depende del árbol.

## Recuentos y localización 3D

| Método | Vistas | Limón (194) | Manzana (181) | Naranja (212) | Pera (157) | Error medio | Pares 3D ≤5 cm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Caja |5|189|199|189|160|6,32 %|592|
| Caja |6|184|187|183|150|6,65 %|591|
| Centroide |5|189|204|194|173|8,49 %|564|
| Centroide |6|186|193|187|153|6,27 %|563|
| Círculo |5|189|191|186|168|6,84 %|600|
| Círculo |6|185|187|179|159|6,20 %|597|
| Elipse |5|191|205|185|166|8,32 %|574|
| Elipse |6|190|191|179|153|6,43 %|574|

La caja gana con cinco vistas. A seis vistas, sustituir la caja por el círculo reduce el error en 0,45 puntos. Frente a la referencia de cinco vistas, el círculo con seis reduce el exceso en manzanas de 18 a 6 y en peras de 3 a 2. Aumenta el déficit en limones de 5 a 9 y en naranjas de 23 a 33. El círculo con cinco vistas consigue el mayor número de parejas espaciales. El conteo también depende de centros espurios y omisiones que pueden compensarse.

## Error de proyección

Sobre las mismas 17.812 parejas de máscaras con IoU ≥0,50, se mide la distancia euclídea en píxeles al centro de fruits.json proyectado con la pose correspondiente. La asignación es uno a uno sin exigir clase. Estas métricas agrupan todas las parejas. El error de conteo, en cambio, pondera cada árbol por igual.

| Centro | Mediana px | P90 px |
|---|---:|---:|
| Caja |2,69|7,43|
| Centroide |3,31|7,78|
| Círculo |2,21|6,85|
| Elipse |2,75|7,39|

Se conserva la caja COCO original con centro (x+w/2, y+h/2). El centroide promedia los índices de los píxeles activos. El círculo mínimo y la elipse usan todos los contornos exteriores de la máscara sin simplificar. En 72 de 25.939 máscaras no se pudo ajustar una elipse válida dentro de la caja y se usó el centroide. El centro mueve tanto la trayectoria 2D como los rayos 3D, conservando anchura y altura. Las anotaciones se usan solo para evaluar.

## Validación y decisión

Se eligió el menor error medio entre tres árboles, desempatando por más coincidencias espaciales, y se puntuó el cuarto. Con cinco vistas fijas, seleccionar el estimador así da 7,59 %. Con seis fijas da 7,82 %. Al elegir también las vistas da 9,29 % (185 limones, 199 manzanas, 179 naranjas y 168 peras). El radio de fusión ya se había explorado en estos árboles. La comparación es exploratoria y no demuestra una mejora generalizable. Mantener la caja con cinco vistas como referencia y probar el círculo con seis al investigar las frutas con pocas observaciones.

## Reproducción

Se usaron las 480 predicciones en caché, confianza ≥0,30, voto de especie y [fusión conjunta a 100 mm](fusion_3d.md). La caja reprodujo los ocho recuentos y números de coincidencias de la prueba de fusión a ese radio. El 6,48 % de la prueba anterior con seis vistas corresponde a otro radio.

~~~powershell
python -m pip install opencv-python-headless==5.1.0.95
python analysis/centros_rf.py
~~~

[Resultados por árbol y configuración](centros_rf.csv). Los errores de píxel y los casos de sustitución de elipse son independientes del mínimo de vistas y se repiten en ambas filas.
