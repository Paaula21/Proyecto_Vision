# Fusión de centros 3D con RF-DETR

La fusión por reproyección con cinco vistas baja el error observado del 6,98 % al 6,32 %. La selección conjunta de método, radio y vistas deja un 8,90 % al reservar un árbol cada vez, frente al 8,81 % del [experimento anterior](minimo_vistas.md). Con cuatro árboles no hay evidencia suficiente para cambiar el valor predeterminado.

## Comparación por árbol

| Árbol | Real | Original 35 mm, 5 vistas | Conjunta 100 mm, 5 vistas | Error | Original 35 mm, 6 vistas | Conjunta 35 mm, 6 vistas |
|---|---:|---:|---:|---:|---:|---:|
| Limón |194|190|189|2,58 %|185|185|
| Manzana |181|201|199|9,94 %|189|189|
| Naranja |212|186|189|10,85 %|180|183|
| Pera |157|161|160|1,91 %|150|152|
| Error medio | |6,98 %|6,32 %| |7,15 %|6,48 %|

La columna de error individual corresponde a la conjunta de 100 mm y cinco vistas. Las naranjas recuperan tres unidades, el mayor cambio respecto a cinco vistas con la regla original. Los limones pierden una. Los errores medios usan count_error por árbol, con igual peso para los cuatro.

## Diseño

Se mantienen las 480 imágenes de RF-DETR, confianza ≥0,30, las mismas trayectorias y la asignación final uno a uno. Solo cambia la forma de reunir centros. El umbral de vistas se aplica después de esa asignación. El control de 35 mm reproduce recuentos y coincidencias de la prueba anterior para ambos mínimos.

- **Radio** descarta un candidato antes del refinamiento si ya hay un centro dentro del radio. Cero desactiva esa supresión, manteniendo el control de observaciones ya usadas.
- **Conjunta** refina primero cada candidato sin supresión por distancia. Examina pares vecinos desde el más cercano. Si los grupos usan detecciones distintas en una misma vista se conservan ambos. En otro caso se ajusta un centro común con pérdida soft_l1 y se exige profundidad positiva y error de reproyección dentro de la tolerancia en al menos el 80 % de cada grupo. El radio limita los pares examinados. La cercanía por sí sola no produce una fusión.

| Método | Radio mm | 5 vistas | 6 vistas |
|---|---:|---:|---:|
| Radio |0|6,79 %|6,48 %|
| Radio |15|6,79 %|6,48 %|
| Radio |25|6,90 %|6,60 %|
| Radio |35|6,98 %|7,15 %|
| Radio |45|7,01 %|7,82 %|
| Radio |55|7,46 %|8,14 %|
| Radio |65|6,74 %|8,05 %|
| Radio |75|7,25 %|8,45 %|
| Radio |85|8,36 %|10,02 %|
| Radio |100|11,73 %|14,80 %|
| Conjunta |35|6,79 %|6,48 %|
| Conjunta |55|6,32 %|6,51 %|
| Conjunta |75|6,32 %|6,51 %|
| Conjunta |100|6,32 %|6,65 %|

En cinco vistas los tres radios ganadores dan recuentos idénticos. A 100 mm se emparejan 592 centros con frutas reales a ≤5 cm, uno más que a 55 y 75 mm y que en la referencia. Quedan 145 centros sin pareja y 152 frutas sin localizar frente a 147 y 153. La mejora espacial es pequeña. Para seis vistas el mínimo empata con desactivar la supresión o fijarla en 15 mm.

## Validación por árbol

Se selecciona en tres árboles por menor error medio, después por más coincidencias espaciales y, si persiste el empate, por orden del barrido. Se puntúa únicamente el cuarto. Los mínimos fijos usan 14 variantes cada uno. La búsqueda combinada usa 28.

| Búsqueda | Limón | Manzana | Naranja | Pera | Error reservado medio |
|---|---:|---:|---:|---:|---:|
| Fijar cinco vistas |189|199|178|160|7,62 %|
| Fijar seis vistas |184|189|183|150|6,93 %|
| Elegir también las vistas |184|199|178|150|8,90 %|

Al reservar naranjas, la búsqueda combinada elige supresión a 65 mm y cinco vistas. Pierde 34 naranjas. En el siguiente experimento conviene mantener una referencia fija y revisar los centros ausentes antes de ampliar el barrido.

Ejecutar `python analysis/fusion_3d.py` desde la raíz con la caché y minimo_vistas.csv disponibles. [Resultados completos de las 112 evaluaciones](fusion_3d.csv). La variante de cinco vistas puede ejecutarse con `reconstruct(cam, frames, tracks, min_views=5, joint=True, radius=0.100)`.
