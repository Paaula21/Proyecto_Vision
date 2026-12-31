# Refinamiento multivista de los 710 centros

La búsqueda en profundidad seguida de ajuste robusto consigue 605 parejas a 5 cm frente a 597 inicialmente. En las mismas 597 parejas originales, el error mediano baja de 9,29 a 7,57 mm y el percentil 90 de 25,85 a 18,87 mm. Se mantienen 185 limones, 187 manzanas, 179 naranjas y 159 peras. El error de conteo sigue en 6,20 %.

## Comparación

| Método | Parejas a 3 cm | A 5 cm | A 7,5 cm | Mediana fija mm | P90 fijo mm |
|---|---:|---:|---:|---:|---:|
| Original |556|597|622|9,29|25,85|
| Ajuste robusto |562|599|622|7,69|22,26|
| Ponderación angular |559|598|622|8,02|23,06|
| Búsqueda y ajuste |578|605|623|7,57|18,87|

Los recuentos de parejas se calculan con asignación óptima uno a uno independiente para cada radio. Para medir el desplazamiento se conserva la correspondencia original a 5 cm, incluso si después se supera ese límite. La mediana y el P90 agregan las distancias individuales, sin promediar percentiles por árbol.

| Árbol | Centros | Parejas a 5 cm antes → después | Ganadas / perdidas | Mediana fija mm antes → después |
|---|---:|---:|---:|---:|
| Limón |185|160 → 160|1 / 1|8,60 → 7,18|
| Manzana |187|164 → 166|2 / 0|7,95 → 6,11|
| Naranja |179|155 → 158|5 / 2|10,46 → 9,33|
| Pera |159|118 → 121|3 / 0|10,47 → 9,17|

Ganadas y perdidas se refieren a identidades reales que entran o salen de la asignación. De las 597 parejas originales, 424 centros se acercan, 168 se alejan y 5 quedan iguales. Entre las 11 frutas ganadas están 10 de los 31 casos con indicios de error de profundidad del [diagnóstico anterior](diagnostico_147.md). Quedan 139 frutas y 105 centros sin pareja. La evaluación depende del radio elegido y de cuatro árboles de entrenamiento.

## Procedimiento

Se reconstruye la referencia desde las 480 imágenes en caché con RF-DETR ≥0,30, círculo mínimo, seis vistas y fusión conjunta a 100 mm. Los métodos solo usan cámaras y detecciones fuertes. El identificador de centro es el índice de la reconstrucción original dentro de cada secuencia.

1. Reajustar cada centro sobre sus apoyos finales minimizando el error de reproyección normalizado con pérdida soft_l1. La variante angular pondera más los rayos alejados de la dirección de menor paralaje.
2. En la variante de búsqueda, obtener esa dirección del autovector principal de la suma de productos exteriores de los rayos. Explorar 31 posiciones cada centímetro entre −15 y +15 cm. Puntuar por proximidad a los apoyos y a las detecciones libres de otras vistas, con penalización por desplazamiento. Ante competencia, una detección libre se asigna al centro con menor distancia normalizada.
3. Refinar en 3D con los apoyos combinados. Conservar al menos seis vistas iniciales y el 80 % de los apoyos iniciales, con profundidad positiva. Limitar a 15 cm el desplazamiento desde el original. Si falla el control final, mantener el centro de partida.

Se recomienda usar la búsqueda como paso de localización antes de estudiar duplicados. Para mejorar el conteo hará falta una etapa posterior que sí pueda cambiar el número de centros.

Ejecutar `python analysis/profundidad_rf.py` desde la raíz con el entorno de la prueba de centros y la caché original. [Métricas por árbol](profundidad_rf.csv) y [coordenadas en metros](posiciones_rf.csv). Filtrar method=busqueda para obtener los 710 centros refinados. El ajuste es experimental y no modifica la referencia.
