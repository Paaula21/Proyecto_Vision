# Votación volumétrica de rayos RF-DETR

Mantener el híbrido de 4,07 %. La mejor variante exclusivamente volumétrica con votos débiles alcanza 8,57 %. El rescate más restrictivo con votos débiles llega al 4,35 % y añade una pareja espacial. La mejora espacial más grande con aportes débiles exige aceptar muchos centros sin correspondencia.

![Proyección de máxima evidencia por árbol y umbral](mapas_volumen.png)

Cada píxel muestra el máximo de evidencia a través del eje y. La escala es común y se satura en 5. El brillo no indica por sí solo cuántas frutas distintas hay en una zona.

## Recuentos

| Método | Limón (194) | Manzana (181) | Naranja (212) | Pera (157) | Error medio | Parejas a 5 cm | Sin pareja |
|---|---:|---:|---:|---:|---:|---:|---:|
| Híbrido de referencia |194|187|194|164|4,07 %|647|92|
| Volumen ≥0,30 · 5 vistas |185|184|177|150|6,82 %|619|77|
| Volumen ≥0,05 · 5 vistas |334|306|290|296|66,64 %|638|588|
| Volumen ≥0,05 · 12 vistas |193|176|153|152|8,57 %|615|59|
| Volumen ≥0,05 · calidad 2 |214|193|196|175|8,99 %|628|150|
| Híbrido + rescate ≥0,05 · calidad 2 |227|207|219|198|15,20 %|665|186|
| Híbrido + rescate ≥0,05 · calidad 5 |195|187|194|165|4,35 %|648|93|
| Consenso ≥0,05 · calidad 3,5 |193|186|182|168|6,11 %|646|83|
| Consenso ≥0,30 · calidad 2,5 |193|190|195|165|4,65 %|646|97|

Con cinco vistas y votos desde 0,05 se localizan 29 identidades ausentes del híbrido pero se pierden 38 de las originales. Con doce vistas se reduce el exceso y quedan 59 naranjas de déficit numérico. Con rescate de calidad 2 se ganan 18 parejas sin perder ninguna y aparecen 94 centros adicionales sin pareja. El rescate de calidad 5 gana una pareja en limón y añade un centro sin pareja en pera. Los errores son el promedio por árbol de las diferencias absolutas entre categorías divididas por el total real. Una pareja a 5 cm es un diagnóstico de localización, con asignación uno a uno.

## Método y controles

Se usan los 480 fotogramas almacenados, con 25.939 detecciones fuertes (≥0,30) y 50.142 débiles (≥0,05 y <0,30). La especie se vota con el método anterior. No se repite la inferencia. El volumen independiente no emplea trayectorias ni centros previos.

1. Proyectar el centro del círculo mínimo como rayo desde cada cámara. Recorrerlo cada centímetro en una cuadrícula de 200 × 200 × 180 celdas de 2 cm, origen (−2, −2, 0) en metros. Todos los centros anotados están dentro según la comprobación posterior.
2. En cada celda sumar el máximo de confianza de cada fotograma. Suavizar con una gaussiana de desviación 0,8 celdas. Retener hasta 2500 máximos locales por árbol en vecindad 5 × 5 × 5 y evidencia ≥0,22. Los ocho mapas alcanzaron el límite. El barrido no garantiza incluir todos los máximos útiles.
3. Reproyectar y ajustar dos veces con pérdida robusta ponderada por confianza. Exigir al menos cinco vistas, dos fuertes y separación angular útil de 10°. Las observaciones débiles pueden generar propuestas y respaldarlas, pero no confirmar centros por sí solas. Dar prioridad a mayor calidad, reservar las detecciones utilizadas y exigir 4,5 cm de separación. La calidad suma confianza por uno menos el cuadrado del error normalizado de reproyección.
4. Comparar filtros de vistas y calidad. Para rescate, conservar el híbrido y agregar solo centros sin pareja a 7,5 cm, separados más de 6,5 cm de la base y con seis o más vistas. Para consenso, promediar parejas a 7,5 cm, reasignar detecciones de forma exclusiva y exigir seis vistas y calidad mínima a todos los centros exclusivos.

El mapa, ajuste y selección sumaron aproximadamente 33 s con votos fuertes y 46 s incluyendo débiles en CPU, excluyendo la preparación de máscaras, lectura, consenso y evaluación. Los tiempos se repiten en las filas de cada configuración. Los ocho volúmenes suavizados se guardan en .artifacts/volumen_rf, con sufijo _0 para fuertes y _1 para todos.

## Validación y recomendación

Al elegir por menor error medio entre los once filtros volumétricos directos en tres árboles y evaluar el cuarto, el error reservado medio es 14,06 % incluyendo débiles y 6,82 % con fuertes. Seleccionando entre los siete umbrales de consenso por modalidad se obtiene 10,76 % y 7,86 % respectivamente. Son comparaciones exploratorias sobre cuatro árboles. No se han ajustado los límites por especie. La evidencia débil resulta más útil para proponer ubicaciones a revisar que para aumentar el contador directamente.

Ejecutar en orden desde la raíz con el entorno de RF-DETR y la caché original:

~~~powershell
python analysis/volumen_rf.py
python analysis/consenso_volumen.py
python analysis/mapas_volumen.py
~~~

El híbrido se lee de hibrido_xyz.csv. [Resultados volumétricos](volumen_rf.csv) · [Máximos refinados](volumen_xyz.csv) · [Comparativa de consenso](consenso_volumen.csv) · [Coordenadas del mejor consenso experimental](consenso_volumen_xyz.csv).
