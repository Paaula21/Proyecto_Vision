# Recortes guiados por el híbrido 3D

Mantener el híbrido original (4,07 %). Rescatar solo por falta de vistas dio 4,20 % sin nuevas parejas. Extenderlo a calidad insuficiente dio 4,25 % con una pareja adicional. Ninguna regla redujo el error medio.

| Secuencia | Real | Base | Solo faltan vistas | Ambos grupos | Error con ambos | Parejas base → ambos |
|---|---:|---:|---:|---:|---:|---:|
| Limón |194|194|194|194|0,00 %|161 → 161|
| Manzana |181|187|188|188|3,87 %|175 → 175|
| Naranja |212|194|194|195|8,02 %|163 → 163|
| Pera |157|164|164|165|5,10 %|148 → 149|
| Total |744|739|740|742| |647 → 648|

La métrica oficial promedia el error relativo por árbol y especie. El total más cercano a 744 oculta mayor sobreconteo en manzana y pera. En naranja se descuenta una omisión numérica sin aumentar las coincidencias espaciales. La pera 3026 es la única identidad adicional a 5 cm. La referencia tenía 92 centros sin pareja y 97 frutas ausentes. Con ambas reglas quedan 94 y 96.

## Selección y coste

| Árbol | Menos de 6 vistas | Solo calidad baja | Candidatos probados | Recortes | Confirmaciones | Segundos CPU |
|---|---:|---:|---:|---:|---:|---:|
| Limón |1|12|12|48|1|136,97|
| Manzana |6|22|28|112|7|357,94|
| Naranja |2|12|13|52|6|173,65|
| Pera |10|11|20|80|2|243,26|
| Total |19|57|73|292|16|911,81|

Se reconstruye calidad3_100 con sus 739 centros aceptados. Los 76 descartes son hipótesis exclusivas de una reconstrucción. Se buscan cuatro vistas nuevas por candidato, separadas al menos dos fotogramas, con profundidad positiva, margen de imagen y proyección a ≥10 px de los centros aceptados. Se priorizan máscaras débiles cercanas y proximidad temporal a vistas de apoyo. Tres candidatos sin proyección admisible quedan fuera (uno en limón, naranja y pera). Se cubren 18 de los 19 con pocas vistas. Los 292 recortes corresponden a 218 imágenes. Tiempo adicional de apertura, inferencia y posprocesado, 3,12 s por recorte en CPU. Excluye planificación, carga del modelo, evaluación e inferencia original.

Los recortes de 256×192 se procesan con RF-DETR a 768, Soft-NMS y calibrador original de 3×3 sin consenso entre recortes. Ese calibrador no se reajustó a la nueva escala. Se exige especie votada, confianza ≥0,30 y error del círculo mínimo menor que el máximo de 3 px y 0,35 veces el diámetro equivalente de caja. Se evita reutilizar máscaras con IoU ≥0,50 entre recortes de una misma imagen. La calidad suma confianza × (1 − error normalizado²). La posición se mantiene fija. Se requieren seis vistas y calidad acumulada ≥3. Las etiquetas se usan solo después de seleccionar y confirmar.

## Qué limita la recuperación

Las 16 observaciones nuevas respaldan 14 candidatos. Solo tres superan ambos cortes. El candidato 176 del manzano pasa de cinco a siete vistas. Los candidatos 200 del naranjo y 178 del peral ya tenían siete y ocho vistas y superan el corte de calidad. Solo calidad da 4,11 %, exigir dos confirmaciones da 4,20 % y exigir tres mantiene el 4,07 % sin añadir nada.

Como control posterior, emparejar los 76 descartes con las 97 frutas ausentes a 5 cm encuentra 13 posibles correspondencias (5, 3, 2 y 3 por árbol). Solo dos pertenecen al grupo con pocas vistas, limón 4088 y naranja 1133. Ninguno obtuvo confirmación. De las 49 naranjas ausentes solo 1133 y 1077 tenían un candidato descartado cercano. Añadir todos los descartes a posición fija elevaría las parejas de 647 a 660. Para cubrir el resto harían falta candidatos nuevos o corregir posiciones. Este diagnóstico no establece un techo para otros métodos.

## Reproducción

Ejecutar python analysis/recortes_3d.py y python analysis/evaluar_recortes_3d.py desde la raíz con la entrega extraída y las cachés del híbrido y RF-DETR. La primera ejecución guarda el plan y las predicciones en .artifacts/recortes_3d y permite reanudar. La referencia se comprueba por árbol antes de puntuar.

[Comparativa](recortes_3d.csv) · [76 candidatos](candidatos_3d.csv) · [Ventanas, coordenadas y tiempos](ventanas_3d.csv)
