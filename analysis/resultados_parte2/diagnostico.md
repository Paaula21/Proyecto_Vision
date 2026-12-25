# Diagnóstico previo a la triangulación

La regla de cerrar una trayectoria tras tres ausencias consecutivas divide una misma fruta en varios recuentos incluso con identidades perfectas. Por separado, el modelo evaluado nunca entrenó con manzanas. Estos problemas requieren correcciones distintas.

## Control con anotaciones

Se mantienen el orden 0–119 sin cierre circular, el mínimo de tres observaciones y la tolerancia de dos ausencias de la [prueba 2](prueba2.md). Se usan cajas COCO visibles de al menos 20 píxeles. En el control por identidad se enlazan observaciones exclusivamente por fruit_id, sin estimar movimiento. Los fotogramas de los extremos siguen separados.

| Árbol | Real | Cajas reales + identidad | Cajas reales + 2D | Detector con pareja + identidad | Detector completo + 2D |
|---|---:|---:|---:|---:|---:|
| Limón |194|408|457|213|533|
| Manzana |181|798|954|294|558|
| Naranja |212|340|364|209|298|
| Pera |157|729|938|211|660|
| Total |744|2275|2713|927|2049|

Con cajas reales, el exceso neto ya es 1531 con asociación perfecta. Al usar movimiento 2D aumenta en 438. Esta diferencia neta combina fragmentaciones, fusiones y descartes. Las detecciones con pareja forman una muestra más escasa, por lo que algunos segmentos ni siquiera llegan a tres vistas. Su menor recuento no prueba mejor seguimiento.

## Fragmentación de las predicciones

Sobre las 22.874 detecciones con confianza ≥0,30, asignamos máscaras una a una por imagen maximizando IoU ≥0,50 sin exigir especie. Para cada trayectoria contamos los fruit_id asociados. La identidad dominante es la más frecuente, con desempate por primera aparición. Una trayectoria mixta contiene varias identidades. Una fruta fragmentada aparece en dos o más trayectorias, aunque sea minoritaria.

| Árbol | Frutas fragmentadas / observadas en trayectorias | Mixtas | Sin pareja en ninguna vista | Identidades dominantes distintas | Trayectorias adicionales de identidades repetidas |
|---|---:|---:|---:|---:|---:|
| Limón |130/167|58|106|158|269|
| Manzana |165/178|173|96|170|292|
| Naranja |81/165|35|51|164|83|
| Pera |139/148|188|144|142|374|
| Total |515/658|454|397|634|1018|

Las 2049 trayectorias se descomponen en 634 primeras representaciones, 1018 repeticiones y 397 sin pareja. Las 454 mixtas se solapan con las dos primeras categorías. Faltan 110 frutas como identidad dominante. Incluso descartando las 397 sin pareja quedarían 1652 trayectorias.

## Falsos positivos y sensibilidad

Hay 11.643 detecciones emparejadas y 11.231 sin pareja bajo el criterio elegido. Entre las últimas, 2311 competían por una máscara con IoU suficiente, 6335 tenían solapamiento insuficiente y 2585 no se solapaban con ninguna máscara elegible. El último grupo puede incluir frutas por debajo del umbral de visibilidad.

Al bajar la IoU a 0,30 y repetir la asignación sin cambiar las trayectorias, quedan 185 sin pareja (53, 34, 21 y 77 por secuencia). Solo 116 carecen de todo solapamiento en todas sus vistas (39, 22, 11 y 44). Revisaría esas 116 primero como candidatas a falsos positivos persistentes. No cabe atribuir las 397 a objetos inventados.

## Manzanas

Los SHA-256 de los pesos y las anotaciones coinciden con los metadatos de caché y entrenamiento. La [configuración de la entrega local](../../entrega/team_3/weights/config.json) indica fold 0 y apple como validación. Los identificadores de categoría coinciden entre las dos partes. Las 150 imágenes de entrenamiento contienen 3363 anotaciones de naranja, **0 de manzana**, 4214 de pera y 3807 de limón. Las 4618 manzanas se reservaron en las 50 imágenes de validación.

En la secuencia 02, ninguna de las 15.407 salidas guardadas desde el corte interno 0,05 lleva la clase manzana. A confianza 0,30, las 3337 coincidencias con máscaras reales de manzana se clasifican como naranja. La confusión ya existe antes del voto. La ausencia de positivos explica la falta de aprendizaje supervisado de manzana. Para aislar por qué prevalece naranja frente a las demás clases haría falta comparar con pesos entrenados con las cuatro especies. Esta conclusión se limita al checkpoint utilizado.

## Próxima prueba

1. Verificar que el siguiente checkpoint haya entrenado las cuatro clases y repetir cobertura y voto. Mantener los árboles de Parte 2 fuera del entrenamiento de esa comparación.
2. Evaluar la reasociación tras oclusiones largas mediante reproyección 3D y cierre circular. Comparar repeticiones, identidades ausentes y trayectorias mixtas para evitar reducir el recuento fusionando frutas vecinas.
3. Revisar las trayectorias sin solapamiento antes de endurecer el filtro de confianza.

Reproducción desde la raíz con los datos, pesos y caché locales mediante `python analysis/diagnostico_parte2.py`. El [JSON](diagnostico.json) contiene los dos umbrales de IoU, con clases en orden naranja, manzana, pera y limón. El script comprueba los cuatro recuentos contra la referencia anterior.
