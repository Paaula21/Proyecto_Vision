# Parte 2 · De las máscaras al recuento por árbol

**Resultado integrado en `main.py count`** · 739 frutas estimadas frente a 744 reales. El error medio en CPU es **4,07 %** y en la Tesla T4 con el ZIP original es **3,78 %** (fases 29 y 30) en los cuatro árboles de entrenamiento. En CPU hay 13 de más y 18 de menos. En CUDA hay 12 de más y 17 de menos. La mayor desviación está en naranjas.

| Secuencia | Voto | Real | Predicción CPU | Diferencia | Error CPU |
|---|---|---:|---:|---:|---:|
| 01 | Limón | 194 | 194 | 0 | 0,00 % |
| 02 | Manzana | 181 | 187 | +6 | 3,31 % |
| 03 | Naranja | 212 | 194 | −18 | 8,49 % |
| 04 | Pera | 157 | 164 | +7 | 4,46 % |

[Salida de referencia](resultados_parte2/conteo_hibrido.json) · [Plan inicial](plan_parte2.md) · [Enunciado](../Final%20Project.%20Part%202.pdf) · [Pruebas y próximos pasos](#continuación-de-las-pruebas-y-decisiones)

## Cómo interpretar las pruebas

- **Conteo.** Por árbol, sumar las diferencias absolutas entre predicción y referencia de las cuatro clases y dividir entre el total real. Promediar los cuatro árboles con el mismo peso. Un error de especie penaliza tanto las omisiones como las altas incorrectas.
- **Cobertura.** Una identidad queda cubierta si alguna máscara predicha se empareja con la suya. Salvo indicación, se usa confianza ≥0,30, IoU ≥0,50 y asignación uno a uno sin exigir clase. La cobertura de una fruta en una imagen no garantiza suficientes vistas para triangular.
- **Localización.** Emparejar centros 3D con frutas reales uno a uno hasta 5 cm. El híbrido tiene 647 parejas, 92 centros sin pareja y 97 frutas sin localizar. Un error de profundidad puede contribuir a ambos tipos de fallo. Una buena cuenta puede ocultar errores compensados.
- **Validación.** El 4,07 % describe una regla elegida tras explorar estos datos. Al elegir entre 27 reglas con tres árboles y medir en el cuarto, rotando el reservado, el error medio fue **6,04 %**. Hay un árbol por especie. Las etapas previas también se diseñaron con estos datos, por lo que queda pendiente una evaluación independiente.

## Qué se ha probado y por qué

Cada enlace lleva al informe de la fase, con tablas, condiciones y comandos. Las recomendaciones de esos informes reflejan lo que se sabía en ese momento. La configuración integrada se describe más abajo.

### Observación y detección

| Fase | Prueba y resultado | Decisión |
|---|---|---|
| 0 · [Visibilidad](plan_parte2.md) | 480 imágenes, 120 por vuelta. El máximo visible por árbol es 84, 107, 75 y 87. Con paso 2 se pierde una naranja incluso con máscaras reales. | Conservar todos los fotogramas como referencia y considerar el cierre de la vuelta. |
| 1 · [Mask R-CNN](resultados_parte2/README.md) | La entrega team_3 cubre 677/744 frutas. Lectura, preparación e inferencia con extracción de máscaras suman 3.676,8 s en CPU. | Guardar máscaras por imagen para comparar métodos sobre las mismas observaciones. |
| 2 · [Máximo y seguimiento](resultados_parte2/prueba2.md) | Con 22.874 observaciones, el máximo da 81,13 % y el seguimiento por velocidad y asignación uno a uno, 235,99 %. | El máximo omite caras ocultas. El seguimiento cuenta repetidamente tras perder una fruta. |
| 3 · [Fragmentación y clase](resultados_parte2/diagnostico.md) | Tras tres ausencias se corta la trayectoria. De 397 sin pareja a IoU 0,50, solo 116 nunca solapan. El modelo no entrenó con manzanas y clasificó como naranja las 3.337 parejas del manzano. | Revisar el checkpoint antes de cambiar el voto. |
| 4 · [RF-DETR definitivo](resultados_parte2/rfdetr.md) | team_g3, cuatro especies. Cubre 714/744, gana 37 identidades y acierta los cuatro votos. 34,07 s por imagen en CPU, 16.354,18 s acumulados. | Mantener la imagen completa y nueve recortes. Los tiempos de ambas entregas incluyen operaciones distintas. |

### Reconstrucción y refinamiento

| Fase | Prueba y resultado | Decisión |
|---|---|---|
| 5 · [Geometría](resultados_parte2/triangulacion.md) | Con poses y centros exactos, los pares válidos pasan la tolerancia de 0,01 mm. Error de conteo con proyecciones exactas 1,63 % y con cajas anotadas 6,38 %. Sobre 25.939 observaciones RF, máximo 57,90 %, seguimiento 243,55 % y triangulación 12,18 %. | Usar triangulación como referencia. Las anotaciones solo sirven para controles y evaluación. |
| 6 · [Vistas](resultados_parte2/minimo_vistas.md) | Cinco vistas dan 6,98 %. Seleccionando el umbral por árbol reservado, 8,81 %. | Comparar cinco y seis por su cercanía. |
| 7 · [Fusión](resultados_parte2/fusion_3d.md) | 112 evaluaciones de radio, método y vistas. La reproyección conjunta con cinco vistas da 6,32 %. La selección por árbol da 8,90 %. | Reajustar con las observaciones compartidas y estudiar el centro de máscara. |
| 8 · [Centro 2D](resultados_parte2/centros_rf.md) | Error con cinco/seis vistas. Caja 6,32/6,65 %, centroide 8,49/6,27 %, círculo 6,84/6,20 %, elipse 8,32/6,43 %. | Círculo mínimo y seis vistas por su posición proyectada y su conteo. |
| 9 · [Confianza débil](resultados_parte2/recuperacion_rf.md) | Con detecciones de 0,05 a menos de 0,30, caja con cinco y círculo con seis. El doble respaldo del círculo da 6,08 %, tres parejas más y nueve centros extra sin pareja. | Conservar 6,20 % sin recuperación para evitar altas dudosas. |
| 10 · [147 ausencias](resultados_parte2/diagnostico_147.md) | 710 centros, 597 parejas. Con identidad real se localizan 67 de las 75 ausencias con seis o más coincidencias. | Reunir tramos separados y mejorar profundidad. |
| 11 · [Profundidad](resultados_parte2/profundidad_rf.md) | Ajuste robusto, angular y búsqueda en profundidad. La búsqueda eleva las parejas a 605 y baja la mediana de 9,29 a 7,57 mm en las parejas originales. | Conservar los 710 centros y el 6,20 %. |
| 12 · [Oclusiones](resultados_parte2/asociacion_rf.md) | 17 variantes. Fusionar con 60 % de acuerdo elimina dos centros en peras y baja a 5,88 %. Recuperar tramos logra seis parejas más con 6,44 %. | Estudiar cuándo reemplazar un centro existente. |
| 13 · [Sustitución](resultados_parte2/sustitucion_rf.md) | 19 variantes de sustitución, fusión y altas. `multivista_cerca` da 5,05 %. Permitir centros cercanos añade 17 sin mejorar las parejas frente a `multivista_60`. | Usar esta rama y buscar confirmación independiente. |
| 14 · [Epipolar](resultados_parte2/epipolar_rf.md) | Triangulación directa sin seguimiento. Siete vistas dan 5,77 % y 653 parejas, 34 más que la rama anterior. | Aprovechar las localizaciones exclusivas de cada método. |
| 15 · [Consenso](resultados_parte2/hibrido_rf.md) | 609 frutas comunes, 10 exclusivas de trayectorias y 44 epipolares. La unión ideal cubre 663. La regla `calidad3_100` conserva 647 parejas y da 4,07 %. | Integrar esta regla fija. La unión ideal usa identidades reales solo para diagnóstico. |

### Intentos de superar el 4,07 %

| Fase | Resultado | Decisión |
|---|---|---|
| 16 · [81 ausencias comunes](resultados_parte2/diagnostico_81.md) | 45 naranjas, 73 cítricos en total y 66 casos con menos de seis máscaras coincidentes. Otras 16 frutas se pierden al combinar las ramas. | Separar fallos de detección y pérdidas de consenso. |
| 17 · [Multiescala](resultados_parte2/piloto_escalas.md) | 24 imágenes, 709 identidades visibles. Cobertura, falsos positivos y segundos totales medios por imagen. 3×3 da 77,72 %, 421 y 36,04. 4×4 da 79,13 %, 461 y 60,92. 5×5 da 79,83 %, 509 y 94,50. Dirigidos da 80,54 %, 528 y 50,39. | Mantener 3×3 por coste y precisión. Este piloto mide detección. |
| 18 · [Recortes 3D](resultados_parte2/recortes_3d.md) | Rescatar por falta de vistas da 4,20 % sin nuevas parejas. Incluir calidad insuficiente da 4,25 % y una pareja más. | Descartar el rescate automático. |
| 19 · [Volumen](resultados_parte2/volumen_rf.md) | Votación de rayos con confianza débil, 8,57 %. El rescate restrictivo combinado da 4,35 % y una pareja extra. | Conservar el mapa como diagnóstico. |
| 20 · [Clasificación 3D](resultados_parte2/clasificacion_3d.md) | Validación anidada por árbol. Con umbrales ajustados, logística 7,76 %, Random Forest 6,94 % y Gradient Boosting 6,07 %. | Frente al 6,04 % de selección híbrida no hay ventaja clara. |
| 21 · [Clasificación selectiva](resultados_parte2/selectiva_3d.md) | Proteger el consenso fuerte y clasificar casos ambiguos con Gradient Boosting o Random Forest. El mejor cambio efectivo, Random Forest entrenado con ambiguos, da 4,11 %, 80 centros sin pareja y una pareja menos. | Mantener la geometría sin clasificador en producción. |

## Fase 22 · Integración y revisión de código

1. [main.py](../main.py) registra `count` junto a `detect`. En el repositorio, Mask R-CNN toma el dispositivo de los parámetros cuando no se especifica al escribir predicciones. Se actualizaron los archivos de pesos simulados de las pruebas. El [empaquetador](preparar_entrega_parte2.py) conserva el `detect` RF-DETR del ZIP original y añade el mismo `count` en una copia.
2. [cli.py](../src/counting/cli.py) ordena las cámaras, valida el número de vistas y procesa imágenes o máscaras. [detector.py](../src/counting/detector.py) carga una vez RF-DETR a 768, combina imagen y nueve recortes con penalización de borde 0,8, Soft-NMS, consenso y calibración. Se añadieron RF-DETR y OpenCV a [requirements.txt](../requirements.txt).
3. [geometry.py](../src/counting/geometry.py) vota una especie por árbol normalizando por imagen desde 0,70 y usa 0,30 si hace falta. Para localizar usa todas las clases desde 0,30. Combina trayectorias de seis vistas con fusión a 100 mm, profundidad y sustitución, y la vía epipolar de siete vistas.
4. `hybrid` promedia parejas uno a uno hasta 10 cm. Conserva los consensos y exige a los exclusivos al menos seis vistas y calidad acumulada ≥3. Cada observación se asigna una vez por vista y aporta su confianza ponderada por el error de reproyección. Los 5 cm de evaluación se usan solo al comparar con anotaciones.
5. Se escribe una fila por secuencia y categoría, con ceros para las demás. La ejecución normal prescinde de anotaciones, scripts de análisis y posiciones precalculadas.

## Reproducción desde la raíz

Con Python 3.12 y el entorno virtual activado, instalar las dependencias. Extraer las imágenes de `fruits_part2.zip` en `fruits_part2/train/seq_XX/images/`. Para inferencia, colocar el ZIP definitivo de la parte 1 en `entrega/team_g3.zip` o usar `--weights-dir` con detector.pth, inference.json y calibrador.json. Los archivos grandes se distribuyen aparte.

```bash
python -m pip install -r requirements.txt
python main.py detect --help
python main.py count --input fruits_part2/train --output counts.json --device cpu
```

Para repetir la prueba central sin recalcular la red, hacen falta los 480 JSON de máscaras. Si faltan, generarlos una vez con `python analysis/inferencia_g3_parte2.py` a partir del ZIP original y las imágenes. El tiempo anterior en CPU fue de unas 4 h 32 min. Para revisar solo la interfaz, las pruebas sintéticas funcionan sin imágenes ni pesos.

```bash
python main.py count --input fruits_part2/train --cache-dir .artifacts/g3_p2/pred --output counts_cache.json
python -m unittest discover -s tests -p "test_*_cli.py"
python analysis/preparar_entrega_parte2.py
```

- [11 pruebas de detect](../tests/test_detect_cli.py) y [2 de count](../tests/test_count_cli.py) superadas con la caché local. Se cubren una fruta desde 21 vistas, un árbol vacío y la igualdad de las 16 filas. Sin caché la prueba de cuatro árboles se omite.
- El ZIP generado en `entrega/parte2/team_g3.zip` se extrajo y reprodujo las 16 filas con cámaras y máscaras sin anotaciones. Se comprobó `detect --help`. En CPU se repitió la inferencia del primer fotograma de la secuencia 01 y coincidieron sus 214 máscaras y las observaciones filtradas. La fase 23 completa la validación desde imágenes en CPU.
- Para reconstruir el historial, seguir los comandos de los informes en orden. Los primeros experimentos requieren la entrega anterior `team_3`. Los clasificadores usan `scikit-learn==1.10.0` solo en análisis. Los CSV y JSON de resultados permiten revisar las decisiones sin ejecutar la red.

## Continuación de las pruebas y decisiones

**Referencia congelada** · `calidad3_100`, seis vistas por trayectoria y siete en epipolar. Se prioriza el error medio de conteo. Como control de generalización, comparar también por árbol y contar cuántas frutas quedan a 5 cm. En pruebas con la misma cuenta se prefiere la variante con más parejas y, después, la más sencilla. No elegir una regla diferente por especie con un solo árbol de cada una.

### Fase 23 · Validación de la entrega

[Validador](validar_zip.py) · `python analysis/validar_zip.py --device cpu` o `--device cuda`. Requiere el ZIP generado en la fase 22, la primera imagen de la parte 1 y las imágenes de las cuatro secuencias. Extrae una copia temporal, bloquea conexiones de socket y resolución de nombres desde Python y copia únicamente imágenes y metadatos de entrada. Las referencias se leen en el proceso evaluador después del conteo. Guarda las salidas en `.artifacts/validacion_zip_cpu/` o `.artifacts/validacion_zip_cuda/`.

- **Parte 1.** Dos ejecuciones de `detect` sobre `img_000001.jpg` devuelven 227 máscaras por ejecución. Se comprueban identificador, rango de puntuación, categoría, dimensiones 960 × 1280 y límite de 300. La primera preparación de la parte 2 falló por permisos de enlaces físicos en Windows. Se sustituyeron por copias y se verificó la presencia de las 480 imágenes.
- **Parte 2.** [Ejecución completa en CPU](resultados_parte2/validacion_zip_cpu.json) desde las 480 imágenes, sin caché ni anotaciones. Las 16 filas coinciden exactamente con la referencia, incluidos los doce ceros. Al contrastar con counts.json se obtiene 4,06602047 %. El programa tardó 22.177,73 s (6 h 09 min 38 s, 46,20 s por imagen con carga y reconstrucción). La prueba de detect duró 179,50 s aparte. La medición de 34,07 s por imagen de la fase 4 tenía otro alcance y otra carga del equipo. No se puede atribuir la diferencia a la geometría.
- **Reempaquetado.** Tras actualizar el README se compararon los ficheros con los de la ejecución completa. Los pesos y el código coinciden byte a byte salvo geometry.py, cuyo formato de texto cambió. Se verificaron tanto sus líneas normalizadas como la igualdad del árbol sintáctico de Python. El informe conserva ambas listas de huellas. Se repitieron 13 pruebas de interfaz y 5 de consistencia, todas correctas.
- **Recursos.** PyTorch informa de que CUDA no está disponible en este equipo. El validador mide tiempo de pared por comando y, con CUDA, el pico reservado por PyTorch. La fase 29 mide la T4 de Colab. Falta medir la GPU de evaluación. No extrapolar un tiempo de GPU desde CPU.

### Fase 24 · Qué pasó con las 16 pérdidas del consenso

[Auditoría por identidad](resultados_parte2/perdidas_consenso.csv) · [60 evaluaciones](resultados_parte2/posicion_consenso.csv) · `python analysis/posicion_consenso.py`

Se cruzan las asignaciones a 5 cm de las dos ramas con el resultado final. Se comprueba si quedaba otro centro válido compitiendo, si el promedio alejó el centro o si un exclusivo no superó el filtro.

| Causa | Limón | Manzana | Naranja | Pera | Total |
|---|---:|---:|---:|---:|---:|
| Calidad inferior a 3 con al menos seis vistas | 4 | 3 | 1 | 3 | 11 |
| Menos de seis vistas | 1 | 0 | 1 | 0 | 2 |
| El promedio rebasa 5 cm | 0 | 1 | 2 | 0 | 3 |

Los tres promedios corresponden a 2094, 1007 y 1205. Quedan a 55,99, 50,41 y 67,50 mm. Los otros trece casos necesitan cambiar la admisión de exclusivos. Cambiar solo el promedio no resuelve el principal problema.

Se comparan radios de 50, 75 y 100 mm y cinco posiciones para cada pareja. Media, extremo de mayor calidad, mejor de los dos extremos y la media, solo trayectoria y solo epipolar. La calidad se mide por reproyección de cada configuración completa y se vuelve a asignar al combinar. La geometría toma las decisiones sin consultar identidades.

| Regla | Limón | Manzana | Naranja | Pera | Error | Parejas |
|---|---:|---:|---:|---:|---:|---:|
| Media 100 mm | 194 | 187 | 194 | 164 | 4,07 % | 647 |
| Media 75 mm | 194 | 188 | 194 | 164 | 4,20 % | 648 |
| Mejor posición 100 mm | 194 | 185 | 194 | 165 | 3,95 % | 647 |
| Epipolar 100 mm | 194 | 185 | 194 | 165 | 3,95 % | 647 |
| Mejor posición 50 mm | 194 | 186 | 194 | 164 | 3,93 % | 645 |

**Decisión.** Reservar 50 mm como candidato para árboles nuevos. La mejora observada procede de una sola manzana menos y pierde dos parejas netas. A 100 mm se ganan dos unidades de conteo en manzana pero se añade una pera de más. Al elegir entre las 15 reglas con tres árboles y rotar el cuarto, el error medio es 4,64 %. Mide la selección dentro de esta familia. Las etapas previas ya se ajustaron en los cuatro árboles.

### Fase 25 · Filtros para centros exclusivos

[108 evaluaciones](resultados_parte2/filtro_consenso.csv) · `python analysis/filtro_consenso.py`

Se protegen las parejas a 100 mm. Para media, mejor posición y epipolar se comparan nueve reglas. Se mide el ángulo máximo útil de las vistas asignadas, se exige separación respecto a centros de referencia o se relaja la calidad de 3 a 2 para candidatos a 10 cm o más con al menos seis vistas. Se prueban 15° y 30°, y separaciones de 50 y 75 mm.

- Con la media y 30° el rescate pasa a 200, 193, 200 y 169. Recupera ocho parejas y añade 15 centros sin pareja. El error sube al 5,76 %. Solo una de las seis altas en naranja se traduce en una pareja adicional.
- El mínimo de 15° por sí solo conserva la referencia. Con 30° se pierden un limón y una manzana, con 4,06 %. La distancia de 75 mm lleva a 4,50 % y 643 parejas.
- La selección por árbol reservado da 6,33 %. Se descarta añadir filtros. La referencia continúa en `main.py count` para no sustituir una regla ya verificada por una ganancia de una unidad dependiente del árbol.

### Fase 26 · Las 45 naranjas y los recortes de entrenamiento

[Detalle de las 45](resultados_parte2/naranjas_piloto.csv) · [Ventanas para las 200 fotos](resultados_parte2/recortes_entrenamiento.csv) · `python analysis/recortes_parciales.py`

Cruce de las ausencias con los seis fotogramas de naranja del piloto. Cada fruta cuenta como máximo una vez por método. El área es su máximo visible en la secuencia completa.

| Área máxima en píxeles | Ausentes | Visibles en la muestra | 3×3 | 4×4 | 5×5 | Dirigidos |
|---|---:|---:|---:|---:|---:|---:|
| 20–99 | 13 | 4 | 1 | 1 | 0 | 1 |
| 100–299 | 25 | 22 | 2 | 2 | 2 | 3 |
| ≥300 | 7 | 5 | 3 | 3 | 2 | 3 |

Los dirigidos añaden la identidad 1180. Ya tenía siete coincidencias en la vuelta original y fallaba la asociación. En los seis fotogramas, el coste medio pasa de 38,66 a 53,04 s y los falsos positivos de 132 a 164. Se mantiene la cuadrícula 3×3. Las 14 ausentes fuera de esta muestra no pueden evaluarse en el piloto.

**Prueba de preparación de datos.** Se mantiene una ventana por foto de la parte 1 y se conserva la rotación en las fotos de índice par. En las impares se maximiza el número de parciales más el de pequeñas más 0,25 veces el de completas. Se ignoran regiones de menos de 20 píxeles. Parcial significa conservar menos del 80 % de la máscara anotada y pequeña significa un área recortada inferior a 300 píxeles. Ambas categorías pueden solaparse.

| Selección | Recortes | Parciales | Pequeñas | Al menos 80 % visible |
|---|---:|---:|---:|---:|
| Rotación | 200 | 228 | 1354 | 1796 |
| Dirigida en la mitad | 200 | 322 | 2771 | 3418 |
| Dirigida con frecuencia equilibrada | 200 | 283 | 2471 | 3053 |

**Decisión.** La variante dirigida sin restricciones selecciona el centro en 64 de 200 fotos. Para evitar este sesgo, se optimiza la asignación de las ventanas impares por el algoritmo de asignación lineal conservando exactamente las frecuencias originales de las nueve posiciones. Se elige esta variante equilibrada para el próximo entrenamiento. Aporta 55 máscaras parciales y 1117 pequeñas adicionales frente a la rotación con el mismo número de imágenes. La densidad cambia y puede elevar la memoria y el coste. Las cifras miden exposición a máscaras, sin evidencia todavía de mejora en inferencia. Las etiquetas de la parte 2 no intervienen en el selector.

`python analysis/preparar_parciales.py` prepara y comprueba la sintaxis de una copia de los módulos originales de entrenamiento. En un entorno Linux con CUDA y las dependencias de entrenamiento de la parte 1, usar el mismo inicializador, 768, semilla 42 y época 10 para ambas recetas. Desde la raíz, para la variante de parciales:

```bash
ROOT=$(pwd)
cd .artifacts/entrenamiento_parciales/team_g3
python -m entrenamiento.entrenar --data "$ROOT/fruits_part1/train" --dataset "$ROOT/.artifacts/datos_parciales" --output "$ROOT/.artifacts/modelo_parciales"
```

Evaluar los dos modelos con el mismo procesamiento 3×3 y calibración equivalente. Registrar cobertura con seis vistas, falsos positivos, recuento por árbol, tiempo y memoria antes de sustituir pesos. Los pesos originales se mantienen intactos.

### Fase 27 · Coste de saltar fotogramas

[24 ejecuciones](resultados_parte2/muestreo_hibrido.csv) · `python analysis/muestreo_hibrido.py` reproduce la interfaz desde las máscaras. Para cada paso se prueba cada desfase, sin elegir el mejor a posteriori. Se mantienen los mínimos y los saltos epipolares en índices de la secuencia reducida. Cambian tanto la cantidad de imágenes como la separación angular.

| Árbol | 120 vistas | 60 vistas, dos desfases | 40 vistas, tres desfases |
|---|---:|---|---|
| Limón | 194 | 135 / 134 | 94 / 99 / 104 |
| Manzana | 187 | 164 / 168 | 144 / 143 / 153 |
| Naranja | 194 | 142 / 143 | 122 / 120 / 122 |
| Pera | 164 | 118 / 118 | 77 / 74 / 79 |
| Error medio | 4,07 % | 24,15 % | 40,47 % |

En los 24 casos se acierta la especie. Sumando los tiempos históricos de inferencia de las imágenes utilizadas y promediando los desfases, se estiman 16.354, 8.177 y 5.451 s por las cuatro secuencias en aquella CPU. No incluyen reconstrucción ni carga. La menor densidad angular deja muchos candidatos por debajo de los umbrales. Se descarta el salto directo de imágenes.

### Fase 28 · Adaptación de los umbrales al muestreo

[180 evaluaciones](resultados_parte2/muestreo_adaptado.csv) · `python analysis/muestreo_adaptado.py` requiere la tabla anterior. Sobre los cinco subconjuntos de cada árbol se prueban tres pares de mínimos (trayectorias y epipolar) con calidades 3, 2 y 1,5. El mínimo de soporte exclusivo sigue al de trayectorias. Se mantienen los requisitos internos de refinamiento y recuperación. En cada subconjunto se verifica que 6/7 con calidad 3 reproduzca el recuento previo.

| Mínimos | Calidad | Error con 60 vistas | Error con 40 vistas |
|---|---:|---:|---:|
| 6/7 | 3 | 24,15 % | 40,47 % |
| 6/7 | 1,5 | 20,94 % | 39,00 % |
| 4/5 | 2 | 13,07 % | 26,69 % |
| 4/5 | 1,5 | 11,66 % | 23,83 % |
| 3/4 | 2 | 12,27 % | 24,78 % |
| 3/4 | 1,5 | 10,08 % | 19,90 % |

**Decisión.** Mantener 120 fotogramas. Con la mejor regla reducida, las parejas por vuelta completa de los cuatro árboles bajan de 647 a 624,5 o 554,7 de media entre desfases. Si la GPU no cumple el presupuesto, medir primero el procesamiento de recortes por lotes conservando las vistas. El modo de 60 imágenes solo merece reconsiderarse si las optimizaciones de inferencia no bastan.

## Fase 29 · Validación CUDA en Colab

**El ZIP de entrega da 3,77945639 % en la Tesla T4.** La referencia CPU era 4,06602047 %. Ambos cuentan 739 frutas, pero cambian las cuatro filas de la especie ganadora. Coinciden los doce ceros y los cuatro votos de especie. La mejora observada de 0,29 puntos procede de la reducción del error en naranja y pera, que compensa el aumento en limón y manzana. La suma de errores absolutos baja de 31 a 29.

[Notebook](Validacion_G3_CUDA.ipynb) · [Informe original](resultados_parte2/cuda_t4/informe.json) · [Tiempos de las 480 imágenes](resultados_parte2/cuda_t4/fotogramas.csv) · [Entorno](resultados_parte2/cuda_t4/entorno.txt)

| Árbol | Real | CPU | CUDA del ZIP | Error CUDA | Detector s/imagen | P95 s | Geometría s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Limón | 194 | 194 | 191 | 1,55 % | 1,539 | 1,743 | 5,70 |
| Manzana | 181 | 187 | 189 | 4,42 % | 1,548 | 1,914 | 10,61 |
| Naranja | 212 | 194 | 198 | 6,60 % | 1,421 | 1,649 | 6,74 |
| Pera | 157 | 164 | 161 | 2,55 % | 1,358 | 1,572 | 5,28 |

Se ejecutó el punto de entrada original con PyTorch 2.6.0+cu124 y RF-DETR 1.13.0 en Python 3.12. Los tres ZIP se comprobaron por SHA-256 antes de la extracción. Se copiaron localmente cámaras e imágenes sin etiquetas ni caché de detecciones. La instrumentación externa sincroniza CUDA tras la inferencia de cada imagen. Se incluye el primer fotograma.

- **Tiempo de pared** de 788,92 s para el proceso de conteo completo, 1,644 s por imagen. La carga del predictor ocupa 8,58 s, el detector 704,04 s y la reconstrucción 28,33 s. Los 47,96 s restantes incluyen arranque, conversión de máscaras, registro, escritura y cierre. La instalación y la preparación de datos quedan fuera. Frente a los 22.177,73 s en CPU se observa una aceleración de 28,1 veces entre equipos.
- **Memoria CUDA** de 0,497 GiB asignados y 0,799 GiB reservados en el pico medido por PyTorch. Estas cifras excluyen memoria ajena al asignador de PyTorch.
- **Parte 1.** El comando detect devuelve 222 máscaras válidas en CUDA y 227 en CPU para la misma imagen. La prueba independiente en GPU tarda 15,63 s. El contrato de salida se cumple, sin afirmar equivalencia de las máscaras.
- **Presupuesto.** Al mismo ritmo, 960 imágenes supondrían unos 26 min 18 s en la T4 frente a 60 minutos disponibles. El cálculo duplica también el coste de arranque. La máquina oficial utiliza una RTX 2060 de 6 GB. El margen en la T4 justifica mantener las 120 vistas mientras se comprueba la máquina objetivo.

Para reproducir el análisis, colocar en la carpeta de Mi unidad `Vision G3 - Validacion CUDA Parte 2` el ZIP de entrega `team_g3.zip`, el archivo original `fruits_part2.zip` y `detect_muestra.zip` con `images.json` e `images/img_000001.jpg` de la parte 1. El notebook comprueba las [huellas de esta ejecución](resultados_parte2/cuda_t4/huellas.json). Al reempaquetar pueden cambiar las huellas incluso con archivos idénticos. Comprobar el contenido antes de ajustar esos valores. Ejecutar todas las celdas con GPU. Los informes aparecen en `resultados` en una carpeta por sesión. Para verificar localmente los identificadores, las 480 imágenes y la métrica con las etiquetas del repositorio, ejecutar `python analysis/comprobar_cuda.py analysis/resultados_parte2/cuda_t4`.

## Fase 30 · Control de precisión en la misma T4

[Informe sin autocast FP16](resultados_parte2/cuda_t4/control_fp32/informe.json) · [Medidas por fotograma](resultados_parte2/cuda_t4/control_fp32/fotogramas.csv)

La última celda ejecuta un control adicional si alguna fila difiere. En una copia temporal se sustituye únicamente el contexto de precisión mixta del detector por `nullcontext()`. Se vuelve a ejecutar el conteo sin caché con los mismos pesos, las mismas 480 imágenes y los mismos umbrales. El ZIP de entrega permanece intacto.

| Configuración | Limón | Manzana | Naranja | Pera | Error medio | Tiempo total | Pico reservado |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 194 | 187 | 194 | 164 | 4,07 % | 6 h 09 min 38 s | — |
| T4 · ZIP original | 191 | 189 | 198 | 161 | 3,78 % | 13 min 09 s | 0,799 GiB |
| T4 · sin autocast FP16 | 194 | 187 | 193 | 165 | 4,34 % | 20 min 06 s | 0,723 GiB |

Las tres ejecuciones suman 739. El control coincide con CPU en 14 filas de 16. Quedan una naranja menos y una pera más. Desactivar la precisión mixta reduce las discrepancias sin eliminarlas. El control tarda 417,37 s más y eleva el error en 0,56 puntos frente al ZIP original. El detector ocupa 1.123,84 s y el pico asignado es de 0,434 GiB. La comparación cubre una ejecución por configuración. Harían falta repeticiones y un cruce de máscaras antes de atribuir cada diferencia a una operación concreta.

**Decisión.** Conservar la precisión mixta del ZIP y las 120 vistas disponibles. La variante original tiene el menor error observado y el menor tiempo. El 3,78 % corresponde a esta T4 y a estos cuatro árboles de entrenamiento. Informar por separado del 4,07 % de CPU. Para comprobar el control, repetir el comando anterior con la subcarpeta `control_fp32`.

## Próximos pasos y criterios de aceptación

1. En la RTX 2060 de evaluación confirmar el tiempo y el pico de memoria del proceso completo, incluida la carga. Comprobar el límite del enunciado antes de decidir si compensa agrupar recortes en lotes. Mantener el orden de las detecciones y evaluar el efecto de la precisión mixta.
2. Entrenar la variante equilibrada con GPU y contrastarla con el entrenamiento original. Exigir una mejora del error por árbol sin una pérdida sistemática de cobertura en cítricos. Separar el coste de entrenamiento del coste de inferencia.
3. Reservar árboles nuevos para la evaluación final. Mantener fijos los umbrales y comparar la media a 100 mm, la posición mejor respaldada a 50 mm y la alternativa a 100 mm. Registrar las cuatro clases, el error de cada árbol, el promedio, las parejas a 5 cm cuando existan coordenadas y los centros sin pareja. No incorporar etiquetas de evaluación a la selección de ventanas.

Para comprobar la consistencia de las tablas sin pesos ni imágenes, ejecutar `python -m unittest discover -s tests -p test_decisiones_parte2.py`.
