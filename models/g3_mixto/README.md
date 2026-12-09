# RF-DETR mixto con consenso

Checkpoint EMA de la época 10. RF-DETR-Seg Small 1.13.0, resolución 768.
Se entrenó con 200 fotos originales y un recorte 3×3 por foto, con 200 lotes por época y semilla 42.
En inferencia usa la foto completa y nueve recortes, penalización de bordes 0.8, Soft-NMS, consenso entre vistas y calibración de puntuaciones. El límite es de 300 detecciones por imagen.

Instala PyTorch y TorchVision compatibles con tu GPU, `rfdetr==1.13.0` y `pycocotools==2.0.11`. Ejecuta desde la raíz del repositorio:

```sh
git lfs pull
python -m colab_vision.rfdetr_entrega_main detect --input /ruta/datos --output /tmp/predicciones.json --device cuda
```

La entrada contiene `images.json` e `images/`. El SHA-256 de los pesos es `e3b483efa2b8eb41dad45eb1f58ce522fad4e88923521fe9140ee6e9490b9d96`.

El [diagnóstico](metricas_diagnostico.json) registra AP 0.337, AP pequeño 0.260 y 293.6 s en una T4 para las 200 fotos de entrenamiento. Queda pendiente medir el modelo en el conjunto oficial del profesor.

## Código del 3×3

- **Entrenamiento.** [`add_training_crops`](../../analysis/recortes_entrenamiento_rfdetr.py) selecciona un recorte solapado por foto, recorta las máscaras RLE y recalcula sus áreas y cajas.
- **Inferencia.** [`grid_windows`](../../src/rfdetr_inference.py) genera los nueve recortes para cada foto. [`inference.json`](inference.json) activa esa cuadrícula junto con Soft-NMS y consenso.

Para reproducir el entrenamiento desde las 200 fotos originales extraídas, instala `rfdetr[train]==1.13.0` en un entorno con CUDA. Ejecuta desde la raíz del repositorio:

```sh
python -m analysis.entrenar_final_rfdetr train --mixed-crops \
  --data /ruta/fruits_part1/train --dataset /tmp/g3_datos --output /ruta/resultado_mixto \
  --minutes-per-fold 55 --device cuda
```

El protocolo registra el hash del código de entrenamiento. El entrenamiento para al completar la época 10 y guarda `training/epoch_010.pth`. Para usar el modelo publicado, los pesos y el calibrador ya están en esta carpeta.
