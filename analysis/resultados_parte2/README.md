# Parte 2 · Cobertura del Mask R-CNN de team_3

Se procesaron los 480 fotogramas en orden, de uno en uno, sin reentrenar. La cobertura mide si una fruta anotada obtiene alguna coincidencia durante la vuelta. Todavía usamos las identidades reales para medirla, por lo que estos resultados no son predicciones de conteo.

| Árbol | Detectadas / reales | Cobertura | ≥3 vistas | Media s | Mediana s | P90 s | Inferencia total s | Imágenes con 300 salidas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Limón |175/194|90,2 %|164|9,08|10,40|11,89|1089,3|10|
| Manzana |179/181|98,9 %|173|5,46|4,63|9,30|654,9|0|
| Naranja |179/212|84,4 %|163|6,78|8,15|9,13|813,2|0|
| Pera |155/157|98,7 %|149|7,80|6,41|11,97|935,9|88|
| Total |688/744|92,5 %|649|7,28|6,44|11,36|3493,3|98|

## Método y decisión

Umbral interno 0,05, máscaras binarizadas a 0,5. Por imagen, asignación uno a uno que maximiza la suma de IoU de máscaras entre predicciones y anotaciones de al menos 20 píxeles. Se ignora la especie y se usa la unión ordinaria incluso con iscrowd. Se descartan pares por debajo de IoU 0,5. Cada corte de confianza se evalúa repitiendo la asignación sobre las mismas salidas.

| Confianza | Frutas con ≥1 vista | ≥3 vistas | Pares / predicciones | % emparejado | Frutas con ≥1 vista al relajar IoU a 0,3 |
|---|---:|---:|---:|---:|---:|
|0,05|688|649|12392 / 92291|13,4 %|716|
|0,30|677|634|11643 / 22874|50,9 %|704|
|0,70|586|484|7712 / 9537|80,9 %|608|

Probar primero confianza 0,30 para asociar en 2D y conservar las detecciones débiles para recuperar trayectorias por reproyección. Se reduce un 75,2 % el volumen de candidatos a cambio de 11 frutas. El filtro posterior no acelera el detector. En peras conviene revisar duplicados antes de ampliar el límite de 300. Las naranjas concentran 33 de las 56 omisiones. Al relajar IoU se recuperan 28 frutas en conjunto, lo que justifica revisar la segmentación parcial antes de reentrenar. Una predicción sin pareja puede corresponder a una máscara imprecisa, un duplicado o una fruta por debajo de 20 píxeles.

## Coste y reproducción

Intel Core i7-1255U, CPU, cuatro hilos de PyTorch 2.6.0+cu124, semilla 42. Carga del modelo 4,54 s. Se cronometra la llamada al modelo, incluida la primera imagen. Con lectura, preparación y extracción de máscaras se midieron 3676,8 s acumulados, sin carga, escritura de caché ni evaluación. Los tiempos variaron durante la ejecución. El promedio de CPU supera los 3,75 s por imagen disponibles para todo el programa en la máquina oficial. Hace falta medir en GPU antes de decidir el paso de muestreo.

Desde la raíz, con el entorno del proyecto, los datos y la entrega local en entrega/team_3, ejecutar en orden:

~~~powershell
python analysis/inferencia_parte2.py
python analysis/cobertura_parte2.py
~~~

Pesos detector.pth con SHA256 c04c8fafe550380225431b11fd8069442f1cf8c51f0046067b4398008433a1a5. La inferencia reanuda desde .artifacts/cobertura_p2. Para una medición independiente mover antes esa carpeta a otra ubicación. Los archivos incluyen cajas, centroides, máscaras por intervalos, clases y puntuaciones.

- [Cobertura por visibilidad, confianza e IoU](cobertura.csv). Las predicciones totales solo aparecen en las filas all.
- [Tiempos por fotograma en segundos](tiempos.csv).
- [Error de centros en píxeles](centros.csv). Mediana y percentil 90 frente al centro físico proyectado por área visible para los pares de referencia.
