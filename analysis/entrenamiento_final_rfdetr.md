# Modelo final RF-DETR · 200 imágenes

El usuario eligió RF-DETR-Seg Small como modelo final tras el piloto de pera y
naranja. No se ejecutan los folds pendientes de manzana y limón. Se usan todas
las imágenes originales, con las cuatro clases: orange, apple, pear, lemon.

Receta: rfdetr[train]==1.13.0, resolución 768, batch 1, acumulación 4,
semilla 42, EMA, learning rates 1e-4/encoder 5e-5, calendario coseno de 20 épocas.
Un callback detiene el entrenamiento al terminar la época 10. Esto conserva el
calendario del piloto; no es un calendario nuevo comprimido a 10 épocas.
La inferencia usa foto completa y cuatro recortes, umbral 0,01, NMS de máscaras
a IoU 0,55 y máximo 300 detecciones. Los IDs RF-DETR 0–3 se exportan como 1–4.

Las máscaras se conservan como RLE; no se pierden sus componentes desconectados.
El lector RF-DETR excluye crowd de los positivos de entrenamiento. La carpeta
valid es un alias técnico de train exigido por el lector: la validación del
entrenador y sus pasos de sanity están desactivados. No hay validación reservada.

Se exporta el checkpoint EMA completo de época 10. Los estados de optimizador
se guardan en los hitos 5 y 10 para reanudar. Una interrupción puede obligar a
repetir las épocas desde el último hito; no se garantiza una trayectoria bit a bit
idéntica tras reiniciar. El archivo historial.json guarda loss media y tiempo por época.

El informe ejecuta el evaluador original del profesor sobre las 200 fotos.
Calcula AP, AP50, AP75, AP por especie, AP agnóstico, accuracy y AP por tamaño,
antes y después de calibrar. El calibrador se ajusta con predicciones del mismo
modelo sobre train. Ambas variantes se etiquetan como métricas de entrenamiento.
No son métricas independientes ni una estimación del ranking o del test oculto.

Las dos pasadas ejecutan el main.py real en procesos nuevos, con conexiones de
Python bloqueadas y sin leer anotaciones desde el detector. El tiempo total
incluye Python, imports, carga, inferencia, fusión, calibración y escritura JSON.
Se comprueba el formato con el evaluador y que el paquete sin comprimir no supere
500 MB. La criba de recursos exige <=5 GiB y tiempo de 200 fotos duplicado <=1200 s.
No certifica el hardware RTX 2060 ni un test de tamaño diferente.

El paquete incluye pesos, código de detección, requirements, evaluador,
protocolo y código de entrenamiento dentro de entrenamiento_codigo.zip.
No incluye datos, predicciones ni estados de optimizador. Sus requisitos usan
Torch 2.6.0+cu124/TorchVision 0.21.0+cu124, probados localmente en Python 3.12;
el entrenamiento Colab conserva su Torch/TorchVision. El informe declara
explícitamente que la instalación limpia de la entrega sigue sin comprobarse.

Para reproducir, extraer el ZIP de código en una carpeta nueva e instalar
`rfdetr[train]==1.13.0`, pycocotools y el par compatible Torch/TorchVision.
Se requieren los datos originales fuera del código. Ejecutar desde esa carpeta:

```bash
python -u -m analysis.entrenar_final_rfdetr train --data /ruta/fruits_part1/train --dataset /tmp/g3_rf_datos --output /ruta/resultados_finales --code-archive /ruta/g3_rfdetr_final_200_codigo_v1.zip --device cuda
python -u -m analysis.entrenar_final_rfdetr report --data /ruta/fruits_part1/train --dataset /tmp/g3_rf_datos --output /ruta/resultados_finales --code-archive /ruta/g3_rfdetr_final_200_codigo_v1.zip --device cuda
```

Mantener el mismo código y runtime para reanudar; si cambian, conservar los
resultados anteriores y elegir una salida nueva. El directorio dataset es local,
no una carpeta de Drive: contiene enlaces a las imágenes.

Archivos finales en la salida:

- training/epoch_010.pth: pesos EMA.
- training/historial.json: pérdida y duración por época.
- metricas_entrenamiento.json, metricas_entrenamiento.csv e informe_entrenamiento.md.
- predicciones_train_raw.json y predicciones_train_calibradas.json: fuera del ZIP.
- estado_entrega.json: tiempo, memoria, hashes y limitaciones.
- team_g3.zip: candidato de entrega; no subir al campus sin revisar el estado.

Para evaluar otras imágenes anotadas, ejecutar main.py detect sobre una carpeta
con images/ e images.json y después evaluar.py con su annotations.json. El detector
no usa ese archivo. La independencia de esas imágenes debe comprobarse aparte.
