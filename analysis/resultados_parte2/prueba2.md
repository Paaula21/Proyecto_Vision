# Prueba 2 · Máximo frente a seguimiento 2D

Ejecutar desde la raíz con el entorno del proyecto mediante `python analysis/conteo_parte2.py`. Usa los 480 JSON de la [primera prueba](README.md) sin volver a ejecutar la red. El umbral 0,30 conserva 22.874 observaciones. Ambos métodos usan las mismas detecciones, incluidas las de clase discrepante.

| Árbol | Especie votada | Real | Máximo | Error máximo | Trayectorias | Error 2D | Inicio / fin |
|---|---|---:|---:|---:|---:|---:|---:|
| Limón | Limón |194|76|60,82 %|533|174,74 %|46 / 48|
| Manzana | Naranja |181|64|135,36 %|558|408,29 %|32 / 28|
| Naranja | Naranja |212|52|75,47 %|298|40,57 %|18 / 39|
| Pera | Pera |157|74|52,87 %|660|320,38 %|29 / 31|
| **Media por árbol** | | | | **81,13 %** | | **235,99 %** | |

Se aplica la fórmula de count_error del [enunciado, §4.2](../../Final%20Project.%20Part%202.pdf) directamente, sumando diferencias absolutas por clase y dividiendo por el total real de cada árbol. Al ignorar la especie, los errores relativos medios son 63,45 % y 185,99 %. El manzano recibe 558 naranjas con seguimiento, así que su error incluye las 181 manzanas omitidas además de las 558 naranjas añadidas.

Según el [plan](../plan_parte2.md), solo para votar se priorizan las predicciones ≥0,70. Se normaliza la suma de confianzas por imagen y se promedian las imágenes con votos. Al repetir el voto desde 0,30 se mantienen las cuatro decisiones. El manzano asigna un 96,36 % del voto a naranja y cero a manzana. Conviene revisar las etiquetas y la clasificación de Parte 1 antes de ajustar el voto.

El máximo toma la imagen más poblada. El seguimiento extrapola el centro de caja a velocidad constante, inicialmente cero. Usa asignación uno a uno por distancia dividida por el diámetro medio (raíz del área de caja), coste de ausencia 1,5 y hasta dos imágenes perdidas. Solo cuenta trayectorias con tres observaciones o más. Inicio y fin indican cuántas de ellas tocan los fotogramas 0 y 119, respectivamente. No se unen los extremos en esta referencia.

El seguimiento mejora solo en naranjas. En peras sobran 503 trayectorias y como máximo 29 podrían unirse emparejando directamente los extremos. Conviene medir la fragmentación mediante fruit_id y las trayectorias sin correspondencia antes de atribuir el exceso a una causa. El seguimiento tardó 0,194 s en conjunto, excluyendo lectura, voto e inferencia.

Se guardan [máximo](maximo.json) y [seguimiento](seguimiento2d.json) en formato de entrega, además del [detalle por secuencia](comparativa2d.json).
