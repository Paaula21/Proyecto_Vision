# Parte 2 · De las máscaras al recuento por árbol

**Resultado integrado en `main.py count`** · 739 frutas estimadas frente a 744 reales. El error medio es **4,07 %** en los cuatro árboles de entrenamiento. La diferencia neta de cinco frutas esconde 13 de más y 18 de menos. La mayor desviación está en naranjas.

| Secuencia | Voto | Real | Predicción | Diferencia | Error |
|---|---|---:|---:|---:|---:|
| 01 | Limón | 194 | 194 | 0 | 0,00 % |
| 02 | Manzana | 181 | 187 | +6 | 3,31 % |
| 03 | Naranja | 212 | 194 | −18 | 8,49 % |
| 04 | Pera | 157 | 164 | +7 | 4,46 % |

[Salida de referencia](resultados_parte2/conteo_hibrido.json) · [Plan inicial](plan_parte2.md) · [Enunciado](../Final%20Project.%20Part%202.pdf) · [Pruebas y próximos pasos](#próximos-pasos)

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
- El ZIP generado en `entrega/parte2/team_g3.zip` se extrajo y reprodujo las 16 filas con cámaras y máscaras sin anotaciones. Se comprobó `detect --help`. En CPU se repitió la inferencia del primer fotograma de la secuencia 01 y coincidieron sus 214 máscaras y las observaciones filtradas. La integración completa desde las 480 imágenes y CUDA siguen pendientes.
- Para reconstruir el historial, seguir los comandos de los informes en orden. Los primeros experimentos requieren la entrega anterior `team_3`. Los clasificadores usan `scikit-learn==1.10.0` solo en análisis. Los CSV y JSON de resultados permiten revisar las decisiones sin ejecutar la red.

## Próximos pasos

1. **Validar la entrega desde cero.** Extraer el ZIP en una carpeta limpia sin red. Ejecutar `detect` sobre una muestra de parte 1 y `count` con imágenes, cámaras y manifiesto, sin caché ni etiquetas. Comparar clases, las 16 filas y cualquier diferencia de máscaras con la referencia.
2. **Medir CUDA antes de añadir recortes.** Usar `--device cuda`, medir tiempo total con carga, memoria máxima y tiempo por secuencia. Comparar con el presupuesto oficial. Si se excede, probar lotes y después muestreo alterno, volviendo a medir cobertura, vistas suficientes y error por árbol.
3. **Revisar las 16 pérdidas del consenso.** Cruzar [identidades](resultados_parte2/hibrido_frutas.csv) con [centros](resultados_parte2/hibrido_xyz.csv). Separar fallos por emparejamiento, promedio y soporte. Probar conservar el centro mejor respaldado en vez de promediar y vigilar duplicados.
4. **Priorizar las 45 naranjas ausentes.** Usar el [diagnóstico por fruta](resultados_parte2/diagnostico_81.csv) para separar fragmentos pequeños de oclusiones. Comparar entrenamiento con recortes parciales frente a la base 3×3 con igual presupuesto. Medir cobertura a seis vistas, falsos positivos, tiempo y conteo.
5. **Congelar parámetros antes de evaluar árboles nuevos.** Registrar error por especie, media por árbol, parejas a 5 cm, centros sin pareja y coste. Mantener el híbrido como referencia hasta confirmar la mejora fuera de estas cuatro secuencias.
