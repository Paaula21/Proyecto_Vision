# g3 · Qué hemos probado y qué queda pendiente

## Resumen

La decisión mejor respaldada es entrenar Mask R-CNN con fotos completas y añadir cuatro recortes al predecir. En validación por árbol, los recortes mejoraron el AP agnóstico medio de 0,1569 a 0,1768 y ayudaron en los cuatro árboles. La ganancia sigue siendo pequeña frente al objetivo del grupo. El AP de la nueva entrega en el ranking sigue pendiente.

| Prueba | Resultado | Lectura |
|---|---|---|
| Cinco épocas, con las 200 fotos de entrenamiento también en evaluación | AP 0,2240 con fotos completas y recortes al predecir. AP 0,2305 con entrenamiento mixto | Sirve para comprobar el flujo sobre fotos vistas. |
| Cuatro árboles reservados, fotos completas en el entrenamiento | AP agnóstico medio 0,1569 con foto completa y 0,1768 añadiendo recortes | Mejora consistente al predecir con recortes. |
| Cuatro árboles reservados, entrenamiento mixto | AP agnóstico medio 0,1549 con foto completa y 0,1757 añadiendo recortes | Prácticamente empatado con entrenar solo con fotos completas. |
| Conservar detecciones pequeñas de la foto completa en la fusión | AP agnóstico 0,1768 → 0,1758. AP pequeño agnóstico 0,1211 → 0,1192 | Se mantuvo la fusión original de recortes a 800. |
| Recortes a 960 en inferencia | AP agnóstico 0,1768 → 0,1818. AP pequeño agnóstico 0,1211 → 0,1282 | Mejora en manzana y limón. Baja el AP global en pera y naranja. Candidata experimental. |
| Mask R-CNN v2, piloto en pera | AP agnóstico 0,0992 → 0,0179. AP pequeño agnóstico 0,0690 → 0,0126 | El piloto v2 de 3 épocas quedó muy por debajo de la referencia de 5. |
| Volteo horizontal al predecir | Implementado como prueba opcional en el cuaderno de escala | Pendiente de una comparación confirmada. |

En la preliminar g3 obtuvo AP 0,166 y AP agnóstico 0,168. El grupo g8 obtuvo AP 0,423 en ese mismo test. Las cifras de validación por árbol usan una partición distinta y el AP agnóstico ignora la especie, por lo que la comparación de ranking sigue siendo la de la preliminar hasta que el profesor evalúe una nueva entrega.

## Dónde se pierde la fruta pequeña

En las 200 fotos reservadas, 4.216 de 9.693 frutas pequeñas tenían una máscara con IoU de al menos 0,50. Solo un 6,4 % de las frutas con menos de 64 píxeles visibles alcanzó ese umbral.

El diagnóstico por etapas situó el problema antes de la fusión. Para pera y naranja, las propuestas cubrieron el 50,7 % y 64,8 % de la fruta pequeña. La cobertura después de generar máscaras cayó al 37,1 % y 49,9 %, respectivamente. El límite final de 300 eliminó la última coincidencia válida de siete frutas pequeñas en pera y de ninguna en naranja.

## Código y artefactos

- **GitHub.** Los [cuadernos](../colab_vision/), el código de evaluación y las pruebas se pueden revisar desde la rama del PR. Para reconstruir los ZIP de código, ejecutar `python colab_vision/empaquetar_codigo.py`. El comando deja los paquetes en `.artifacts/colab_codigo`.
- **Drive del equipo.** Las fotos del curso, los pesos y las salidas grandes siguen en `Mi unidad/colab_vision`. Los informes cuelgan de `resultados/`.
  - Comparación por árbol en `g3_validacion_profesor_ep5/comparacion_profesor.json`.
  - Fusión en `g3_fusion_fruta_pequena/comparacion_fusion.json`.
  - Diagnóstico en `g3_diagnostico_etapas/diagnostico_etapas.json`.
  - Recortes a 960 en `g3_escala_tta/recortes_960/comparacion_inferencia.json`.
  - Piloto v2 en `g3_maskrcnn_v2_fold1_ep3/comparacion_maskrcnn_v2.json`.
- **Entrega verificada.** `resultados/g3_fusion_fruta_pequena/entrega/team_g3.zip` usa cinco épocas de entrenamiento sobre las 200 fotos completas y la fusión original a 800. La comprobación en Colab procesó 10 fotos en 49 s, reservó 4,21 GiB y estimó 16 min 21 s para 200 fotos. Queda por medir el tiempo y el AP en la máquina del profesor.
- **Validación.** Las 40 imágenes generadas con IA sirven como material auxiliar. La evaluación principal reserva uno de los cuatro árboles que tienen anotaciones oficiales. Cada árbol corresponde a una especie, de modo que esta validación mide detección y máscaras con AP agnóstico.
