# g3 · Experimentos de mejora y modelo final RF-DETR

## Resultado y alcance

Se eligió RF-DETR-Seg Small como modelo final y se entrenó con las 200 imágenes
oficiales y las cuatro especies. El checkpoint EMA corresponde a la época 10,
con calendario de aprendizaje de 20 épocas. El paquete se generó y ejecutó sin
conexiones de Python sobre las 200 fotos: 173,38 s en Tesla T4, 786 432 000 bytes
de memoria GPU reservada y 138 605 614 bytes sin comprimir. El ZIP ocupa
128 573 036 bytes. La prueba no certifica una RTX 2060 ni un test de otro tamaño.

El AP final de entrenamiento calibrado es **0,278458**. No es un AP de validación:
el detector y el calibrador usaron esas mismas imágenes. No existe un resultado
independiente que demuestre superar el AP 0,423 comunicado del primer grupo.
AP50 0,527117 tampoco puede compararse con ese AP 0,423.

Las mejoras y pilotos anteriores ya se documentaban parcialmente en la
[PR #28](https://github.com/Paaula21/Proyecto_Vision/pull/28). Este registro reúne
la continuación, sus decisiones y el entrenamiento final. Los pesos, los datos,
las predicciones y los ZIP binarios permanecen en Drive; aquí se versionan código,
cuadernos y resúmenes pequeños de métricas.

## Diagnóstico y evaluación

- Se utiliza el evaluador original de máscaras COCO, con IDs de clase 1–4,
  RLE comprimido, máscaras a resolución original y máximo de 300 detecciones.
- Las cuatro fuentes son cuatro árboles, uno por especie. Reservar un árbol
  elimina esa especie del entrenamiento. Para ese desarrollo se informa AP
  agnóstico, que no exige acertar la especie; no se confunde con AP del ranking.
- Se corrigieron y comprobaron la codificación RLE, la evaluación de máscaras,
  el filtrado por IDs y el paso de tensores al dispositivo del detector. El
  diagnóstico por etapas y tamaño señaló problemas con frutas pequeñas,
  propuestas y calidad de máscaras. Las partes desconectadas de una misma fruta
  deben seguir siendo una única instancia.
- La calibración inicial exploratoria no se usa como prueba independiente.
  En las comparaciones posteriores, cada calibrador se ajusta con predicciones
  del mismo detector sobre sus 150 fotos de entrenamiento; el árbol reservado
  no participa ni en entrenamiento ni en ajuste del calibrador.
- Se distinguen tiempos de entrenamiento/desarrollo e inferencia. El límite
  de 20 minutos del enunciado corresponde a toda la detección del test, incluida
  la carga del modelo. La instalación puede acceder a Internet; detectar no.

## Escala y fusión con Mask R-CNN

La referencia usa Mask R-CNN ResNet-50 FPN con pesos COCO y anclas 16–256.
Se añadieron foto completa más cuatro recortes, fusión/NMS de máscaras,
conservación de detecciones pequeñas, recortes a 960 y la opción de volteo.
Los cuadernos separan variantes y conservan la procedencia de sus resultados.

Resultados previos de desarrollo documentados en la PR #28:

| Comparación | AP agnóstico medio antes | Después |
|---|---:|---:|
| Añadir recortes a la inferencia | 0,1569 | 0,1768 |
| Entrenamiento mixto con recortes al predecir | 0,1768 | 0,1757 |
| Recortes de 800 a 960 | 0,1768 | 0,1818 |

Conservar detecciones pequeñas de foto completa dio AP pequeño 0,1192 frente
a 0,1211 de la referencia. El piloto Mask R-CNN v2 de tres épocas en pera dio
AP agnóstico 0,0179 frente a 0,0992 de la referencia de cinco épocas. Estas
pruebas no justificaron cambiar la receta por esas alternativas.

Primera fase completada con los cuatro árboles, cinco épocas y calibración estricta:

| Variante | AP agnóstico | AP pequeño agnóstico | AP50 agnóstico | AP75 agnóstico | Estimación para 200 fotos en T4 |
|---|---:|---:|---:|---:|---:|
| tiles800 | 0,1768 | 0,1211 | 0,3739 | 0,1505 | 961,3 s |
| tiles800 calibrado | 0,1922 | 0,1287 | 0,3878 | 0,1706 | 961,5 s |
| tiles960 | 0,1818 | 0,1282 | 0,3794 | 0,1561 | 986,2 s |
| tiles960 calibrado | 0,2007 | 0,1381 | 0,3978 | 0,1807 | 986,5 s |

Se seleccionó tiles960 con calibración para continuar. La inferencia necesaria
para ajustar el calibrador es coste de desarrollo, no trabajo que repita el
profesor durante la detección.

## Comparación de épocas de Mask R-CNN

Se reutilizaron los checkpoints históricos de manzana y pera y se entrenaron
solo las trayectorias que faltaban de naranja y limón. Se recalcularon las
predicciones de 5/8/12 con el mismo código y runtime, recortes a 960 y calibración.
La trayectoria antigua de pera se había reanudado sin restaurar el estado
aleatorio: no se presenta como réplica exacta de entrenamiento sin cortes.

| Época común | AP agnóstico calibrado | AP pequeño agnóstico | AP50 agnóstico | AP75 agnóstico | Estimación para 200 |
|---|---:|---:|---:|---:|---:|
| 5 | 0,2034 | 0,1381 | 0,3999 | 0,1825 | 939,2 s |
| 8 | **0,2176** | **0,1571** | 0,4285 | 0,1966 | **904,4 s** |
| 12 | 0,2145 | 0,1539 | 0,4272 | 0,1896 | 1228,4 s |

Se eligieron ocho épocas comunes: mejoraban los cuatro árboles frente a cinco.
Doce no mejoraban la media y su estimación superaba 20 minutos. La primera
fase y esta fase usan ejecuciones distintas; la comparación de épocas usa su
propia referencia de cinco recalculada, no mezcla sus tiempos o cachés.

Se implementaron opciones de RPN, multiescala, augmentation, anchors8 y copy-paste,
con checkpoints, guardas de partición y selección común. Quedaron como propuestas
desactivadas: no se atribuyen mejoras experimentales a recetas no ejecutadas.

## Piloto RF-DETR-Seg Small

Se cambió de arquitectura buscando una alternativa a ajustes pequeños de Mask
R-CNN. RF-DETR 1.13.0 usa pesos COCO, resolución 768, batch 1, acumulación 4,
EMA y cinco vistas al predecir. Acepta directamente RLE y conserva componentes
desconectados. Su lector excluye crowd de los positivos, a diferencia del
entrenamiento anterior: se compara una receta completa, no una ablación pura.

Se probaron pera y naranja, con presupuesto de 35 minutos por árbol. Ambos
completaron diez épocas de un calendario de veinte y se evaluó ese hito común.

| Árbol reservado | Mask R-CNN 8 épocas calibrado | RF-DETR 10 épocas calibrado |
|---|---:|---:|
| Pera | 0,134202 | 0,188489 |
| Naranja | 0,201365 | 0,223472 |
| Media de los dos | 0,167783 | **0,205980** |
| AP pequeño medio | 0,117860 | **0,141144** |

La ganancia media es 0,038197 AP absoluto, aproximadamente 22,8 % relativo.
RF-DETR sin calibración obtuvo 0,199021. Pasó la criba inicial de memoria y tiempo:
estimaciones de 174,8–244,5 s para 200 fotos; al duplicarlas, 349,5–488,9 s.
Son resultados de dos árboles, no una media de cuatro ni AP del test oculto.
El [resumen JSON](results/g3_rfdetr_piloto/resumen.json) conserva los valores.

## Elección y entrenamiento final con las 200 fotos

Se decidió usar RF-DETR como modelo final y omitir la validación pendiente de
manzana y limón para dedicar el tiempo disponible al entrenamiento final y al
paquete. Es una elección con evidencia parcial; no una validación de cuatro árboles.

Se entrenó desde pesos COCO con todas las imágenes y clases. El calendario de
aprendizaje permanece en veinte épocas y un callback detiene el entrenamiento
al terminar la décima, conservando la receta temporal del piloto. La loss media
bajó de 7,7303 a 3,8054; esto no demuestra por sí solo mejora del AP independiente.
La carpeta valid exigida por el lector es un alias técnico de train y la
validación del entrenador está desactivada. No se reserva ninguna de las 200 fotos.

| Métrica de entrenamiento | Sin calibrar | Calibrado |
|---|---:|---:|
| AP | 0,274196 | **0,278458** |
| AP50 | 0,524121 | 0,527117 |
| AP75 | 0,247139 | 0,251602 |
| AP orange | 0,252963 | 0,258079 |
| AP apple | 0,365351 | 0,370559 |
| AP pear | 0,227171 | 0,230875 |
| AP lemon | 0,251298 | 0,254320 |
| AP agnóstico | 0,279334 | 0,284214 |
| Accuracy | 0,996217 | 0,996217 |
| AP pequeño | 0,195589 | **0,200007** |
| AP mediano | 0,762026 | 0,773958 |
| AP grande | 0,960965 | 0,962401 |

Se evaluaron 200 imágenes, 15 823 detecciones y 11 076 frutas no crowd.
La calibración aporta 0,004262 de AP en train. La diferencia entre AP agnóstico
y AP es pequeña y la accuracy de las detecciones solapadas es alta; la fruta
pequeña y la precisión de las máscaras siguen siendo la principal debilidad.
No se puede inferir AP del test ni afirmar que se supera al primer grupo.

El [estado final JSON](results/g3_rfdetr_final_200/resumen.json) contiene hashes,
métricas y perfil. Las dos pasadas ejecutan el main.py real en procesos nuevos,
con las conexiones de Python bloqueadas. El detector solo lee images.json e images/.
La pasada final calibrada tardó **173,377 s**, incluyendo Python, imports, carga,
inferencias, fusión, calibración y escritura. Con margen x2 serían 346,755 s.
No se recibieron advertencias de formato del evaluador.

El paquete mide 138,606 MB sin comprimir y 128,573 MB comprimido, por debajo
de 500 MB. Incluye pesos EMA, inferencia, requirements, evaluador, protocolo y
código de entrenamiento. Excluye imágenes, predicciones y estados de optimizador.
El flujo conserva Torch/TorchVision de Colab para entrenar; el paquete fija
Torch 2.6.0+cu124 y TorchVision 0.21.0+cu124, probados localmente en Python 3.12.
**La instalación limpia del paquete final y la ejecución en RTX 2060 siguen pendientes.**

## Reproducción y archivos

Los cuatro generadores escriben ZIP de código con manifiestos SHA-256 y cuadernos
sin salidas precargadas. Se ejecutan desde la raíz con el entorno del proyecto:

```bash
python colab_vision/preparar_plan_competicion.py
python colab_vision/preparar_fase2_epocas.py
python colab_vision/preparar_piloto_rfdetr.py
python colab_vision/preparar_final_rfdetr.py
```

Subir el cuaderno y su ZIP de código a colab_vision y ejecutar en orden con GPU.
Los procesos muestran progreso y tiempos restantes. Los hashes, IDs, runtime y
protocolo impiden mezclar cachés o pesos de otra ejecución. Si cambia el código
o runtime, conservar los artefactos anteriores y elegir una salida nueva.
Los ZIP originales de Drive conservan el código exacto usado en los resultados;
regenerar después de integrar cambios de main crea un manifiesto nuevo.

| Fase | Cuaderno | Carpeta de resultados en Drive |
|---|---|---|
| Escala y calibración | g3_plan_competicion.ipynb | g3_plan_competicion_v1/escala_calibracion |
| Épocas | g3_fase2_epocas_drive.ipynb | g3_plan_competicion_v1/fase2_epocas_originales |
| Piloto RF-DETR | g3_piloto_rfdetr.ipynb | g3_piloto_rfdetr_v1 |
| Modelo final | g3_rfdetr_final_200.ipynb | g3_rfdetr_final_200_v1 |

Todos los directorios anteriores están bajo colab_vision/resultados.
Documentación de la receta: [plan](plan_competicion.md), [piloto](piloto_rfdetr.md)
y [entrenamiento final](entrenamiento_final_rfdetr.md).

Artefactos finales y fuentes de resultados:

- [Comparación de ocho épocas](https://drive.google.com/file/d/16ShSw4WEG-vIfdp9M1EQqkBA7dmP5kFM/view).
- [Conclusión del piloto](https://drive.google.com/file/d/1-7YUhcEXscT2qYZU8twbFaaIZMcIyYno/view).
- [Estado final](https://drive.google.com/file/d/114M-zhLEsMvD-c16DedjKPPJfd68p8uC/view).
- [CSV de métricas de entrenamiento](https://drive.google.com/file/d/1dw5fSuz9zxW6X5UVFyMuMwYlGRFXub2R/view).
- [team_g3.zip](https://drive.google.com/file/d/17tmLa9xi9FuClbS4jReb2KzQBrIqNPcy/view).
- [Cuaderno final en Colab](https://colab.research.google.com/drive/1lAykA-5nAxRjjrVs6KNvkjTnvD8_4217).

## Comprobaciones y límites

Para preparar la PR se integraron los scripts con el main actual, conservando
sus protocolos y evaluación. En esa copia pasaron 56 pruebas unittest; las dos
pruebas funcionales de calibración se ejecutaron además por separado. Se
regeneraron los cuatro ZIP de código y se comprobaron sus manifiestos y celdas.

Se probaron carga y predicción en CPU sin red, máscaras RLE desconectadas,
mapeo de categorías, separación de train/validación, guardas de recursos,
calibración con más de 255 máscaras, exportación de métricas indefinidas como
null, compilación de celdas y extracción independiente de los ZIP de código.
Una prueba técnica ejecutó un lote real de entrenamiento a resolución 96 con
backward, EMA, exportación y posterior recarga. No equivale al entrenamiento
completo, que se ejecutó en la T4 y consta en los resúmenes anteriores.

Queda por comprobar instalación limpia, compatibilidad del checkpoint final
con el entorno fijado de entrega, rendimiento en RTX 2060 y AP del test oculto.
La selección iterativa sobre los mismos árboles es desarrollo; sus mejoras
pueden ser optimistas. La validación externa preparada con otras imágenes
requiere anotaciones revisadas e independencia de árboles antes de informar AP.
