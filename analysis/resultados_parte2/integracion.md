## Parte 2 · Conteo híbrido 3D

Desde la carpeta que contiene main.py, con las dependencias de requirements.txt instaladas, ejecuta

    python main.py count --input RUTA_SECUENCIAS --output counts.json --device cpu

También se admite --device cuda. La entrada contiene sequences.json y una carpeta por árbol con cameras.json e images/. La salida incluye una fila por secuencia y categoría, incluso cuando la cuenta es cero. El comando detect conserva su interfaz.

En la entrega se usan los pesos de weights/. En el repositorio se puede indicar --weights-dir o utilizar entrega/team_g3.zip si no hay pesos RF-DETR extraídos. La carga del detector se realiza una vez por ejecución.

### Método

RF-DETR procesa la imagen completa y nueve recortes. Se conservan las máscaras con puntuación calibrada de al menos 0,30 y se toma el centro del círculo mínimo. Se supone una especie por árbol, elegida por voto normalizado por fotograma.

La primera reconstrucción triangula trayectorias con seis vistas, refina la profundidad y revisa las asociaciones tras oclusiones. La segunda usa pares epipolares y requiere siete vistas. Se emparejan centros uno a uno hasta 10 cm y se promedian las parejas. Los centros exclusivos necesitan seis vistas y una suma de calidad de al menos 3. Cada observación puede respaldar un solo centro por vista.

### Reproducción en el repositorio

    python main.py count --input fruits_part2/train --cache-dir .artifacts/g3_p2/pred --output counts.json

La opción --cache-dir sustituye únicamente la inferencia. Espera un JSON por imagen, por ejemplo seq_01_000.json, con una lista predictions de máscaras COCO, clases y puntuaciones. La caché no se incluye en el ZIP. No se consultan anotaciones, posiciones de frutas ni recuentos de referencia durante el conteo.

| Secuencia | Especie | Real | Conteo | Error absoluto relativo |
|---|---|---:|---:|---:|
| 01 | Limón | 194 | 194 | 0,00 % |
| 02 | Manzana | 181 | 187 | 3,31 % |
| 03 | Naranja | 212 | 194 | 8,49 % |
| 04 | Pera | 157 | 164 | 4,46 % |

La media de los errores por árbol es 4,0660 %. Los cuatro árboles se usaron para ajustar el método. Esta comprobación mide reproducibilidad en entrenamiento. Queda por medir el rendimiento en árboles nuevos.

Se compararon las 16 filas desde 480 archivos de máscaras y se verificó la inferencia en CPU del primer fotograma de la primera secuencia, con coincidencia de las 214 máscaras y las observaciones filtradas. La validación posterior del ZIP desde las 480 imágenes sin caché ni etiquetas reprodujo las 16 filas en 6 h 09 min 38 s en CPU. También se validó detect en una imagen con 227 detecciones. Queda pendiente medir CUDA.
