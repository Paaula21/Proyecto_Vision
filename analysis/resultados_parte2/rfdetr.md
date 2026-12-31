# RF-DETR definitivo · Cobertura y clasificación

Con confianza 0,30 e IoU de máscaras 0,50, RF-DETR detecta 714 de 744 frutas (95,97 %) y acierta los cuatro árboles. Gana 37 frutas y 52 con tres o más observaciones frente a [Mask R-CNN](cobertura.csv). La comparación corresponde a dos entregas completas con distinto entrenamiento y procesamiento.

| Árbol | Total | Mask R-CNN | RF-DETR | RF-DETR ≥3 vistas | Clase correcta entre pares | Voto |
|---|---:|---:|---:|---:|---:|---|
| Limón |194|172|186|174|3853 / 4003|Limón|
| Manzana |181|179|181|181|6089 / 6141|Manzana|
| Naranja |212|171|190|177|4575 / 4576|Naranja|
| Pera |157|155|157|154|2997 / 3092|Pera|
| Total |744|677|714|686|17514 / 17812|4 de 4|

Cada una de las 714 frutas tuvo al menos una coincidencia de clase correcta. Entre las coincidencias, 98,33 % acertaron la especie. De los 298 errores, 241 fueron confusiones entre pera y limón. El manzano pasó de 0 de 3337 aciertos con el [modelo anterior](diagnostico.md) a 99,15 %. Son cuatro árboles, uno por especie, y la cobertura usa identidades anotadas. Falta resolver la asociación para contar.

## Sensibilidad

| Confianza | Frutas | ≥3 vistas | Pares / predicciones | Clase correcta entre pares |
|---|---:|---:|---:|---:|
|0,05|727|704|20417 / 76081|19899|
|0,30|714|686|17812 / 25939|17514|
|0,70|603|543|9060 / 9415|9032|

Usar 0,30 para iniciar la asociación y probar las observaciones débiles para respaldar centros reproyectados. Al bajar a 0,05 se ganan 13 frutas a costa de 50.142 candidatos adicionales. El [CSV](cobertura_g3.csv) incluye IoU 0,30 como diagnóstico. Se maximiza la suma de IoU con asignación uno a uno por imagen sin exigir especie y se excluyen máscaras reales de menos de 20 píxeles. El voto se calcula una vez por secuencia según el plan, con confianzas ≥0,70 normalizadas por imagen y respaldo ≥0,30. Voto, margen y tiempo se repiten en las filas de cada árbol.

## Verificación y reproducción

El SHA-256 de team_g3/weights/detector.pth coincide con el README del ZIP (e3b483efa2b8eb41dad45eb1f58ce522fad4e88923521fe9140ee6e9490b9d96). El checkpoint RFDETRSegSmall, época 10, declara orange, apple, pear y lemon. El README documenta entrenamiento con las 200 fotos y un recorte por foto. La función dataset_metadata de la entrega verifica el hash de las anotaciones y selecciona all_200. Las fotos originales contienen 3363 anotaciones de naranja, 4618 de manzana, 4214 de pera y 3807 de limón. El diagnóstico incluido en el ZIP informa de AP positivo en las cuatro clases.

Desde la raíz, con el entorno del proyecto, entrega/team_g3.zip y ambos conjuntos locales:

~~~powershell
python -m pip install rfdetr==1.13.0
python analysis/inferencia_g3_parte2.py
python analysis/cobertura_g3_parte2.py
~~~

Se ejecutó predict de la entrega a 768, con imagen completa y nueve recortes, peso de borde 0,8, Soft-NMS, consenso y calibrador. La caché local .artifacts/g3_p2/pred conserva 480 JSON con máscaras COCO y tiempos. CPU i7-1255U, cuatro hilos, 16.354,18 s acumulados (34,07 s por imagen), incluida lectura, fusión y escritura del JSON temporal, excluida carga del modelo y evaluación. Falta medir en GPU para comprobar el presupuesto oficial.
