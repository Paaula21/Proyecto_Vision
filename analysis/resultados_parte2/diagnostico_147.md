# Diagnóstico de las 147 frutas sin pareja

**Prioridad experimental.** Reunir observaciones de distintos tramos antes de triangular y volver a ajustar la profundidad con vistas más separadas. Entre las 75 frutas con seis o más coincidencias de máscara, el control con identidades reales sitúa 67 a ≤5 cm. En peras son 33 de 33 y en manzanas 15 de 15. Es una medida de oportunidad con información privilegiada, no una ganancia de conteo esperada.

## Referencia y diagnóstico por árbol

RF-DETR ≥0,30, círculo mínimo, seis vistas, fusión conjunta a 100 mm y sin recuperación. Se reproducen 710 centros, 597 parejas a ≤5 cm, 113 centros sin pareja y 147 frutas sin pareja. El error de conteo es 6,20 %. Las cantidades de esta tabla son frutas físicas, no detecciones.

| Diagnóstico principal | Limón | Manzana | Naranja | Pera | Total |
|---|---:|---:|---:|---:|---:|
| Ninguna coincidencia de máscara |8|0|20|0|28|
| De una a cinco coincidencias |18|2|18|6|44|
| Seis o más, sin tres aciertos juntos en una trayectoria |2|2|1|7|12|
| Hay trayectoria, sin candidato inicial a ≤5 cm |5|11|17|15|48|
| Candidato cercano perdido al seleccionar o refinar |1|2|1|9|13|
| Centro fusionado cercano con menos de seis apoyos finales |0|0|0|2|2|
| **Sin pareja** |**34**|**17**|**57**|**39**|**147**|

La tabla prioriza cobertura antes que geometría para evitar dobles conteos. En cada fotograma se asignan máscaras uno a uno por IoU ≥0,50 sin exigir especie, con área real ≥20 píxeles. La falta de pareja puede reflejar segmentación parcial o competencia entre detecciones. El detector puede usar observaciones que no cumplen este criterio. Por eso las categorías son indicios de diagnóstico. El CSV conserva también la etapa geométrica por separado.

Se busca en cada etapa si hay algún centro a ≤5 cm, independientemente de su identidad. Es una prueba de proximidad, no un seguimiento causal exacto del mismo candidato. Ningún caso perdió su último centro cercano justo en la fusión. En las 147 frutas, sin priorizar el número de coincidencias, cinco tenían un centro cercano tras fusionar que cayó por soporte insuficiente. Relajar únicamente el corte final tiene poco margen.

## Control con identidad conocida

Para cada fruta se reúnen los centros de círculo coincidentes de toda la vuelta. Se inicializa por mínimos cuadrados entre rayos y se refina por reproyección robusta con las mismas tolerancias. Se requieren al menos tres vistas y un par angularmente válido. Las posiciones reales solo sirven para medir el error. El control no exige el filtro final de seis apoyos tras ajustar ni compite con otras frutas.

| Árbol | ≥6 coincidencias | ≥6 dentro de tolerancia al proyectar el centro real | Ajuste a ≤5 cm entre las de ≥6 | Casos con indicio de error de profundidad |
|---|---:|---:|---:|---:|
| Limón |8|5|7|2|
| Manzana |15|14|15|5|
| Naranja |19|11|12|10|
| Pera |33|28|33|14|
| Total |75|58|67|31|

De las 72 con menos de seis coincidencias, solo seis tienen menos de seis vistas anotadas. Bajar el umbral a 0,05 permite llegar a seis coincidencias en 16 de las 72. Manteniendo 0,30 y relajando IoU a 0,30 llegan 11. Estos grupos se pueden solapar. Otras 18 de las 72 se localizan en el control con identidad real y tres a cinco coincidencias. El déficit de cobertura se concentra en naranja (38) y limón (26). Conviene revisar máscaras parciales y tamaños visibles en esos árboles antes de relajar filtros generales.

## Profundidad y tolerancia

En 31 casos un centro final tenía una mayoría estricta de apoyos vinculados a la fruta ausente. En los 31, la mediana de la componente absoluta del desplazamiento a lo largo de los rayos cámara-fruta, dividida por la distancia 3D, superó 0,80. La mediana entre frutas fue 0,987. El ajuste con identidad real localizó 24 de esos 31. Son casos ya incluidos en la tabla principal. Ejemplo: la pera 3041 tiene diez coincidencias, cuatro como máximo en una trayectoria, el centro final más próximo a 181,3 mm y un ajuste con identidad real a 9,8 mm.

| Radio de evaluación | Limón | Manzana | Naranja | Pera | Parejas |
|---|---:|---:|---:|---:|---:|
| 3 cm |148|155|146|107|556|
| 5 cm |160|164|155|118|597|
| 7,5 cm |164|169|162|127|622|
| 10 cm |164|170|166|133|633|

La asignación se recalcula uno a uno para cada radio. Aumentarlo a 10 cm suma 36 parejas y permite coincidencias accidentales entre vecinos. No modifica el conteo.

## Siguiente prueba

1. Reestimar la profundidad de centros ya aceptados reuniendo observaciones de tramos separados, con asignación exclusiva por imagen. Medir primero el desplazamiento de centros existentes sin aumentar el recuento.
2. Generar candidatos entre tramos con mayor separación angular, verificarlos por reproyección en otras vistas y medir contactos con frutas vecinas. Hay 60 casos con seis coincidencias pero sin candidato inicial cercano.
3. En cítricos, estudiar por separado las 28 frutas sin coincidencias y las 36 con una a cinco. No añadir automáticamente centros en árboles que ya tienen exceso de conteo.

Comparar siempre parejas a 5 cm, centros sin pareja y error por árbol. Ejecutar `python analysis/diagnostico_147.py` desde la raíz con el entorno de la prueba de centros y la caché original. [Detalle por fruta](diagnostico_147.csv). Las distancias están en milímetros. Los campos vacíos indican que no se pudo aplicar el control correspondiente.
