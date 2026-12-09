# Grupo g3 · Segmentación de frutas

## Integrantes

- Paula Fernández Jiménez
- Maria Muñoz Martín

## Método

Usamos Mask R-CNN con una ResNet-50 y una pirámide de características. La pirámide permite detectar frutas a distintas escalas y la rama de máscaras delimita la parte visible de cada fruta, incluso si aparece ocluida. El detector distingue naranja, manzana, pera y limón, y devuelve para cada instancia una máscara binaria y una puntuación de confianza.

La inferencia usa un umbral de confianza de 0,05 y binariza las máscaras a 0,5. Devuelve hasta 300 detecciones por imagen en el formato COCO con RLE comprimido. El modelo se carga de `weights/`. En CUDA, el redimensionado final de las máscaras y su codificación se hacen en CPU para reducir el consumo de memoria de la GPU.

## Detección

Usa Python 3.12. Desde esta carpeta:

```bash
python -m pip install -r requirements.txt
python main.py detect --input /ruta/a/entrada --output /tmp/predictions.json --device cuda
```

La carpeta de entrada contiene `images.json` y `images/`. La instalación requiere internet. Los pesos se cargan localmente durante la detección. Para ejecutar el detector en CPU se puede usar `--device cpu`.

## Entrenamiento

El modelo parte de los pesos de Mask R-CNN preentrenados en COCO y ajusta los cabezales a las cuatro especies. Usa las 200 imágenes oficiales de la Parte 1 y sus anotaciones, con tamaño mínimo de 800 píxeles, lotes de una imagen, SGD con tasa de aprendizaje 0,001, momento 0,9, decaimiento de pesos 0,0005 y semilla 42. Se incluyen las anotaciones `iscrowd` como positivos durante el entrenamiento. El evaluador oficial las trata como regiones ignoradas.

Para reproducir el modelo incluido, coloca el conjunto de la asignatura en `fruits_part1/train/` o cambia `--data`. Usa una carpeta de salida nueva.

```bash
python train.py --data fruits_part1/train --all-data --device cuda --epochs 5 --learning-rate 0.001 --min-size 800 --seed 42 --output /tmp/g3_entrenamiento
```

La salida contiene `detector.pth`, `config.json` y `training_history.json`. La primera ejecución de entrenamiento puede descargar los pesos preentrenados. Los pesos entregados se entrenaron en una RTX 5070 Ti con Python 3.12.16, PyTorch 2.7.1+cu128 y TorchVision 0.22.1+cu128. Para reproducir ese entorno de entrenamiento, en un entorno separado instala las dos versiones que se usaron:

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128 torchvision==0.22.1+cu128
```

El `requirements.txt` fija las versiones del proyecto para ejecutar la entrega.

## Validación

Se entrenaron cuatro modelos con la misma configuración que el modelo final, cada uno con un árbol reservado y 150 imágenes de entrenamiento. Para reproducir las particiones, ejecuta `python splits/make_split.py --data fruits_part1/train --out splits`. Luego sustituye `--all-data` por `--splits splits --fold N` en el comando de entrenamiento para cada `N` de 0 a 3 y usa una carpeta distinta por ejecución.

El evaluador oficial puntuó las máscaras de las 50 imágenes reservadas en cada fold. Estos son los resultados a umbral 0,05:

| Fold | Especie reservada | AP agnóstico |
|---|---|---:|
| 0 | Manzana | 0,2215 |
| 1 | Pera | 0,0781 |
| 2 | Naranja | 0,1278 |
| 3 | Limón | 0,1221 |

| Umbral | AP COCO medio | AP50 medio | AP75 medio | AP agnóstico medio ± desviación estándar |
|---:|---:|---:|---:|---:|
| 0,05 | 0,0000 | 0,0000 | 0,0000 | 0,1374 ± 0,0523 |
| 0,25 | 0,0000 | 0,0000 | 0,0000 | 0,1343 ± 0,0506 |
| 0,50 | 0,0000 | 0,0000 | 0,0000 | 0,1262 ± 0,0477 |

Cada árbol tiene una sola especie, por lo que el AP por categoría fue cero para las especies reservadas. El AP agnóstico mide la detección y segmentación sin exigir que coincida la especie. Se eligió 0,05 por su mayor AP agnóstico medio. El checkpoint final obtuvo un AP COCO de 0,1815 y un AP agnóstico de 0,1835 al medirlo sobre sus propias 200 imágenes de entrenamiento.

## Datos y recursos

- [Conjunto oficial de la Parte 1 de Visión por Computador, UMA](https://informatica.cv.uma.es/mod/page/view.php?id=33525)
- [Mask R-CNN ResNet-50 FPN de TorchVision, con pesos COCO V1](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html)
- [COCO](https://cocodataset.org/)
- [PyTorch](https://pytorch.org/), [TorchVision](https://github.com/pytorch/vision), [pycocotools](https://pypi.org/project/pycocotools/), [NumPy](https://numpy.org/) y [Pillow](https://python-pillow.org/)
