# Piloto multiescala con RF-DETR

Mantener 3×3 para el contador actual. Los dirigidos maximizan cobertura y son la alternativa que merece una prueba adicional si hay margen de tiempo. En naranjas suman dos identidades y 32 falsos positivos. No se ha medido un cambio del error de conteo 3D.

## Muestra y protocolo

Se procesaron los fotogramas 0, 20, 40, 60, 80 y 100 en cada árbol, con 709 frutas distintas visibles de las 744 y 1622 observaciones anotadas de al menos 20 píxeles. La cobertura cuenta identidades vistas al menos una vez sobre las 709. La sensibilidad por imagen agrega observaciones acertadas sobre 1622. No es comparable directamente con la cobertura calculada sobre 120 imágenes por árbol.

RF-DETR-Seg Small de team_g3, resolución 768, CPU i7-1255U, cuatro hilos, una imagen de calentamiento aparte. Todas las variantes incluyen la imagen completa. Los recortes de 3×3, 4×4 y 5×5 miden respectivamente 512×384, 384×288 y 307×230 píxeles, con solapamiento. Dirigidos combina 3×3 y cuatro ventanas de 5×5. Se asigna cada máscara de 3×3 con área ≤400 píxeles y confianza entre 0,05 inclusive y 0,30 exclusiva al centro de ventana más cercano. Se eligen las cuatro mayores sumas de confianza sin consultar anotaciones.

Se mantienen Soft-NMS, consenso, penalización de bordes y calibrador de 3×3. El calibrador puede afectar de forma diferente a las otras escalas. Las 24 salidas 3×3 coinciden exactamente con la caché original. Se emparejan máscaras uno a uno por imagen sin exigir clase, con confianza ≥0,30 e IoU ≥0,50. Cada predicción sin pareja es un falso positivo operativo (FP). La asignación maximiza la suma de IoU.

## Resultados

| Método | Frutas / 709 | Cobertura | Aciertos / 1622 | Sensibilidad | FP | Precisión | Aciertos en máscaras de 20–99 px / 620 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3×3 |551|77,72 %|911|56,17 %|421|68,39 %|73|
| 4×4 |561|79,13 %|944|58,20 %|461|67,19 %|95|
| 5×5 |566|79,83 %|955|58,88 %|509|65,23 %|99|
| Dirigidos |571|80,54 %|964|59,43 %|528|64,61 %|100|

| Árbol y frutas visibles | 3×3 | 4×4 | 5×5 | Dirigidos |
|---|---:|---:|---:|---:|
| Limón, 185 |132 / 117|137 / 112|140 / 132|136 / 143|
| Manzana, 174 |154 / 97|154 / 118|157 / 118|157 / 124|
| Naranja, 194 |151 / 132|151 / 149|150 / 175|153 / 164|
| Pera, 156 |114 / 75|119 / 82|119 / 84|125 / 97|

Cada celda indica frutas distintas detectadas / FP acumulados. Frente a 3×3, 4×4 gana 26 identidades y pierde 16, 5×5 gana 31 y pierde 16, y dirigidos gana 20 sin perder ninguna. De las 81 ausencias del diagnóstico, 58 son visibles en la muestra. Los métodos detectan respectivamente 9, 11, 8 y 10 de esas 58. En las 31 naranjas difíciles visibles detectan 6, 6, 4 y 7. Una observación aislada no garantiza una reconstrucción.

| FP por motivo | 3×3 | 4×4 | 5×5 | Dirigidos |
|---|---:|---:|---:|---:|
| Competencia por máscara con IoU suficiente |30|35|43|41|
| Solapamiento insuficiente |339|381|411|423|
| Sin solapamiento con anotación elegible |52|45|55|64|

De los 107 FP extra con dirigidos, 84 tienen solapamiento insuficiente. No todos son objetos inexistentes. A confianza 0,34 en dirigidos se obtienen 557 frutas, 424 FP y 68,64 % de precisión. El umbral se exploró en la misma muestra. Detecta 8 de las 58 difíciles, una menos que 3×3 a 0,30.

## Coste en segundos por imagen

| Método | Vistas | Inferencia y conversión | Media total | Mediana | P90 |
|---|---:|---:|---:|---:|---:|
| 3×3 |10|35,99|36,04|34,64|39,58|
| 4×4 |17|60,84|60,92|58,17|68,51|
| 5×5 |26|94,38|94,50|87,45|103,82|
| Dirigidos |14|50,29|50,39|48,18|55,56|

Cada vista se ejecuta una vez y su tiempo se imputa a todas las estrategias que la usan. Se rota el orden de las cuadrículas. La media total suma lectura, inferencia, conversión y fusión, incluida la selección y la primera fusión en dirigidos. Excluye carga de pesos, calentamiento, escritura y evaluación. Son tiempos reconstruidos con mediciones de CPU, no ejecuciones independientes de extremo a extremo ni mediciones de la GPU oficial.

## Reproducción

Con la entrega extraída en .artifacts/g3_p2/team_g3 y el entorno de RF-DETR, ejecutar python analysis/piloto_escalas.py y después python analysis/evaluar_escalas.py. El primer script reanuda desde .artifacts/piloto_escalas. El segundo usa diagnostico_81.csv solo para medir el subconjunto difícil.

[Resumen por secuencia](escalas_resumen.csv) · [Resultados por fotograma](escalas_imagen.csv) · [Umbrales de dirigidos](escalas_umbral.csv)
