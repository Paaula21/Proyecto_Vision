# Triangulación epipolar sin seguimiento 2D

El mejor conteo directo obtiene 5,77 % con siete vistas frente al 5,05 % de [multivista_cerca](sustitucion_rf.md). Localiza 653 frutas a 5 cm, 34 más que la referencia. Para conteo se conserva la referencia. Para localización conviene investigar el método epipolar, especialmente en peras y manzanas.

| Árbol | Real | Anterior | Directo 6 vistas | Directo 7 vistas | Error 7 vistas | Parejas anterior → 7 vistas |
|---|---:|---:|---:|---:|---:|---:|
| Limón |194|194|206|192|1,03 %|161 → 163|
| Manzana |181|191|219|198|9,39 %|168 → 179|
| Naranja |212|189|202|196|7,55 %|161 → 161|
| Pera |157|163|174|165|5,10 %|129 → 150|
| Total |744|737|801|751| |619 → 653|
| Error medio | |5,05 %|10,68 %|5,77 %| | |

El error es la media del error relativo por árbol y especie. El voto acierta las cuatro clases. En naranja se suman siete unidades sin ganar parejas a 5 cm. En pera el conteo empeora en dos unidades aunque se localizan 21 frutas más. Las parejas son asignaciones uno a uno recalculadas para cada configuración. Las diferencias son netas.

## Efecto del mínimo de vistas

| Mínimo | Error medio | Parejas a 5 cm | Centros sin pareja | Frutas sin localizar |
|---:|---:|---:|---:|---:|
| Referencia anterior |5,05 %|619|118|125|
|4|32,50 %|661|320|83|
|5|19,35 %|658|224|86|
|6|10,68 %|656|145|88|
|7|5,77 %|653|98|91|
|8|7,06 %|643|60|101|
|9|10,78 %|628|37|116|
|10|12,89 %|619|25|125|
|11|16,04 %|602|18|142|
|12|19,48 %|584|10|160|

Al elegir el mínimo con menor error en tres árboles y evaluar el cuarto, se seleccionan 8, 7, 8 y 7 vistas respectivamente. Los recuentos reservados son 178, 198, 179 y 165. El error medio es 9,58 %, frente al 7,29 % de la selección anterior. Ambos resultados son exploratorios, con cuatro árboles y búsquedas distintas.

## Método y controles

1. Leer las 480 imágenes de la caché de RF-DETR a confianza ≥0,30 y calcular los centros de los círculos mínimos de las máscaras. Las cajas anteriores, las trayectorias y los centros refinados no intervienen en la reconstrucción. El CSV anterior solo aporta las columnas comparativas.
2. Para cada imagen usar separaciones de 4, 8, 12, 18, 24, 32, 40 y 50 fotogramas, con cierre circular. Construir la matriz fundamental desde las poses cámara a mundo y los parámetros intrínsecos. Exigir distancia a ambas líneas epipolares menor de 3 píxeles, profundidades positivas y ángulo entre rayos entre 8° y 172°.
3. Triangular por el punto medio del segmento más corto entre rayos. Conservar un candidato por celda de 1 cm y reproyectar en toda la vuelta. Priorizar apoyo multivista ponderado por error. Exigir cuatro apoyos libres y al menos el 60 % de los observados. Refinar con pérdida soft_l1 y mantener una separación de 4,5 cm.
4. Reasignar detecciones de forma exclusiva por imagen. Aplicar el mínimo de vistas después de la asignación. Solo entonces comparar con las anotaciones. La reconstrucción tardó 9,39 s en CPU, excluyendo caché, extracción de círculos, inferencia y evaluación.

En el control sin ruido se proyectaron los 744 centros reales en los pares 0–18 y 110–8, incluido el cruce del final de la vuelta. Los 1488 puntos proyectados por pares tuvieron un candidato a menos de 0,009 mm. Se verificaron los 36 recuentos y números de parejas reconstruyendo las métricas desde las coordenadas exportadas.

## Reproducción

Ejecutar `python analysis/epipolar_rf.py` desde la raíz con el entorno de RF-DETR y OpenCV, la caché y sustitucion_rf.csv. [Resultados completos](epipolar_rf.csv) y [centros en metros](epipolar_xyz.csv). Filtrar views ≥7 para los 751 centros del mejor conteo. Como próxima prueba, medir el acuerdo entre ambos métodos antes de añadir centros, con especial atención a los candidatos de naranja sin pareja.
