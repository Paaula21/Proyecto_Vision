# Piloto RF-DETR-Seg Small

Arquitectura alternativa a Mask R-CNN, con RF-DETR 1.13.0 y sus pesos COCO.
Resolución 768, 100 queries por vista, foto completa más cuatro recortes,
fusión hasta 300 detecciones. Los IDs 0–3 del detector se convierten en 1–4 COCO.
Las máscaras mantienen todas sus partes; no se convierten a polígonos.

Solo folds 1 y 2 (pera y naranja), con las mismas particiones y anotaciones
que el informe de 8 épocas. Entrenamiento con otras tres especies, batch 1,
acumulación 4, LR 1e-4/encoder 5e-5, EMA, jitter de escala, semilla 42.
20 épocas como máximo, presupuesto 35 minutos por árbol. Se compara el mayor
hito completo común entre 5, 10 y 20; el tiempo agotado no cuenta como época.
La validación de categorías del entrenador está desactivada porque la especie
reservada no aparece en train. La evaluación externa usa el evaluador oficial
con categorías ignoradas, igual que la referencia. La calibración solo usa
predicciones del mismo detector sobre sus 150 fotos de entrenamiento.

El lector RF-DETR excluye las anotaciones crowd de los positivos; Mask R-CNN
las incluía. Por ello este piloto compara una receta completa, no aísla únicamente
el efecto de arquitectura. No garantiza mejoras ni AP de competición.

Antes de entrenar y antes de evaluar se mide memoria reservada, carga, inferencia,
fusión y escritura JSON sobre diez fotos con cinco vistas. Exige <=5 GiB y
`2 * (carga + 200 * segundos_por_foto) <= 1200`. Es una criba conservadora en
T4, no una prueba del tiempo en RTX 2060. El test no tiene tamaño garantizado.
La entrega definitiva necesita su propio perfil, carga offline y paquete <=500 MB.
El estado de optimizador guardado aquí puede superar 500 MB: no forma parte
de la entrega. Los pesos exportados probados ocupan ~132 MB.

Se promueve como piloto prometedor si AP mejora >=0,03 absoluto de media,
AP pequeño mejora y ambos árboles ganan frente a 8 épocas/tiles960/calibración.
Una señal positiva requiere evaluar los otros árboles antes de decidir.

Validación local sin GPU: cuatro pruebas de datos/máscaras/criterios; un lote
real de entrenamiento a resolución 96 con backward, guardado de EMA y estado
de optimizador; recarga e inferencia con sockets bloqueados; decodificación
de una máscara RLE desconectada. No se ha medido T4 ni AP de RF-DETR localmente.

Fuentes primarias: [repositorio](https://github.com/roboflow/rf-detr),
[release 1.13.0](https://github.com/roboflow/rf-detr/releases/tag/1.13.0),
[entrenamiento](https://rfdetr.roboflow.com/learn/train/).
Enunciado local: `Final Project. Part 1.pdf`, página 10.
