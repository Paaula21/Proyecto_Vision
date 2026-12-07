# Plan de experimentos de la competición

Después de guardar `seleccion_desarrollo.json`, continuar con
`colab_vision/g3_fase2_epocas_drive.ipynb`. El paquete se genera mediante
`.venv/bin/python colab_vision/preparar_fase2_epocas.py` y reutiliza los checkpoints
históricos de manzana y pera; solo entrena las trayectorias que faltan de naranja
y limón. No activar la celda antigua `TRAIN_RECIPES=['baseline']` para esta
continuación, porque corresponde a una receta nueva y repetiría trabajo.

La continuación copia la receta original de la PR #28 en
`analysis/trayectoria_original/` y exige sus versiones de PyTorch/TorchVision.
Recalcula las predicciones de los tres checkpoints con el mismo código y runtime,
con progreso cada 10 fotos y calibración estricta. Conserva los pesos de origen y
guarda los resultados en `g3_plan_competicion_v1/fase2_epocas_originales`.
La selección toma como referencia 5 épocas **con** calibración y elige una época
común para los cuatro árboles. La ejecución antigua de pera se reanudó sin
restaurar el estado aleatorio; esa limitación se conserva y queda documentada.

El cuaderno `colab_vision/g3_plan_competicion.ipynb` ejecuta la primera comparación
con los checkpoints de `colab_vision/resultados/g3_validacion_profesor_ep5` del Drive.
El paquete `g3_plan_competicion_codigo_v1.zip` se genera con:

```bash
.venv/bin/python colab_vision/preparar_plan_competicion.py
```

El ZIP contiene únicamente los archivos explícitos de código, pruebas y un
manifiesto con sus hashes. No incluye imágenes, pesos, credenciales ni salidas.
El calibrador reutiliza el código de la PR #28 en el commit
`96415e7f2d57e9154a119f93fd964caeaa0c1ac1`.

## Primera ejecución en Colab

1. Abrir el cuaderno y activar una GPU T4.
2. Ejecutar las celdas hasta la primera comparación, incluida. Montar el Drive
   requiere la interacción de la persona propietaria de la cuenta.
3. La comprobación previa valida las particiones y la configuración de los cuatro
   pesos. Cada checkpoint debe excluir las 50 fotos del árbol evaluado.
4. Se comparan recortes a 800 y 960. Para cada uno se ajusta un calibrador con las
   predicciones del mismo detector congelado sobre sus 150 fotos de entrenamiento.
   No se reutiliza el calibrador exploratorio con fuga indirecta.
5. Leer `resultados/g3_plan_competicion_v1/escala_calibracion/informe.md` y
   `comparacion.json`. El informe incluye AP agnóstico, AP pequeño agnóstico,
   AP50/AP75 agnósticos y perfiles de tiempo y memoria.

Los perfiles cuentan carga, inferencia, escritura del JSON y reordenación de
puntuaciones. La inferencia necesaria para ajustar el calibrador es coste de
desarrollo y se almacena por separado. La estimación para 200 fotos debe
comprobarse con la entrega completa en el hardware del profesor.

## Siguientes experimentos

El cuaderno deja estas opciones desactivadas inicialmente para revisar la primera
comparación antes de encadenar entrenamientos largos:

- `RUN_RPN=True`: compara 2000 propuestas posteriores a NMS en inferencia;
  mantiene al menos ese número antes de NMS y el límite oficial de 300 detecciones.
- `TRAIN_RECIPES=['baseline']`: entrena una referencia de 12 épocas por árbol y
  compara los checkpoints 5, 8 y 12, con y sin calibración, usando recortes a 960.
- `multiscale`: cambia únicamente las escalas de entrenamiento y su límite de
  lado largo, manteniendo la escala de evaluación común.
- `augmentation`: añade volteo y variaciones moderadas de iluminación/color.
- `anchors8`: cambia únicamente las anclas de 16–256 a 8–128 píxeles.
- `copy-paste`: añade pegado de una instancia a `augmentation`. Comparar su efecto
  con esa receta; los donantes se restringen al entrenamiento, las partes visibles
  se conservan y la oclusión nueva se resta de las otras instancias.

La referencia nueva usa COCO V1, semilla 42, SGD a 0,001, batch 1 y recorte de
gradiente a norma 5. Reconstruye FrozenBatchNorm de COCO y los mismos parámetros
congelados al reanudar. Por ello conserva una identidad propia: no se presenta
como continuación exacta de los entrenamientos antiguos de Drive.

## Selección y reanudación

Se elige una receta y época comunes por la media de los cuatro árboles. El selector
exige una ganancia de AP medio de al menos 0,003, mayor AP pequeño, mejora en tres
árboles y una estimación dentro de 1200 s / 6 GiB. Las comparaciones deben tener los
mismos IDs, anotaciones, código y runtime. Un informe parcial nunca selecciona ganador.

Esta selección usa la validación como conjunto de desarrollo. Reutilizarla para
muchas decisiones introduce optimismo; el resultado final independiente sigue
siendo el del test oculto. El AP agnóstico de desarrollo no estima directamente el
AP por especie del ranking.

La reanudación de entrenamiento toma el último estado completo con optimizador.
Cada época tiene una semilla reproducible y se repite entera si el corte ocurre a
mitad. No se garantiza igualdad bit a bit entre diferentes GPUs o bibliotecas.
Las predicciones guardadas solo se reutilizan si coinciden protocolo y hashes.
Si cambian el código, los pesos o el runtime de evaluación, usar otra carpeta de
salida. Los artefactos anteriores nunca se sobreescriben para forzar compatibilidad.
