# Sustitución de centros tras oclusiones

El menor error observado es 5,05 % con multivista_cerca frente al 5,88 % de referencia. La mejora de conteo depende de admitir centros muy cercanos. Frente a multivista_60 añade 17 centros sin aumentar las coincidencias espaciales. La opción de menor riesgo en estas secuencias es sustituir_60, que mejora dos posiciones y conserva el conteo.

## Resultados

| Árbol | Real | Base | Solo sustituir | Multivista con separación | Multivista cerca | Error cerca | Parejas base → cerca |
|---|---:|---:|---:|---:|---:|---:|---:|
| Limón |194|185|185|186|194|0,00 %|160 → 161|
| Manzana |181|187|187|189|191|5,52 %|166 → 168|
| Naranja |212|179|179|182|189|10,85 %|158 → 161|
| Pera |157|157|157|163|163|3,82 %|122 → 129|
| Error medio | |5,88 %|5,88 %|6,63 %|5,05 %| | |

| Variante | Sustituciones | Altas | Centros | Parejas ≤5 cm | Sin pareja | Frutas ausentes | Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Referencia |0|0|708|606|102|138|5,88 %|
| Sustituir 60 % |2|0|708|608|100|136|5,88 %|
| Amplia 60 % |2|34|742|622|120|122|7,11 %|
| Alta 60 % |2|6|714|612|102|132|6,28 %|
| Multivista 60 % |2|12|720|619|101|125|6,63 %|
| Alta cerca |3|16|724|612|112|132|5,31 %|
| Multivista cerca |3|29|737|619|118|125|5,05 %|

El error medio da el mismo peso a cada árbol. Las parejas se recalculan por asignación uno a uno a 5 cm. En limón el recuento acierta las 194 unidades pero quedan 33 frutas sin localizar y 33 centros sin pareja. No se puede concluir que un centro sin pareja sea necesariamente un duplicado.

## Decisiones geométricas

Se reproyectan los 710 centros refinados sobre RF-DETR ≥0,30 y se reproduce la [fusión al 60 %](asociacion_rf.md) que elimina dos centros en peras. Se comprueban los cuatro recuentos y números de parejas de referencia. Se conservan las seis vistas y el círculo mínimo.

1. Reutilizar los 39 candidatos de tramos separados. Para cada centro a ≤25 cm sin vistas simultáneas, reajustar la posición con los dos grupos de rayos. Exigir acuerdo del 80 % del tramo recuperado y del 60 % del centro anterior. El control al 40 % dio los mismos resultados.
2. Si el tramo permite explicar dos centros existentes sin vistas compartidas entre ellos, exigir que el ajuste conjunto conserve esos porcentajes antes de fusionar. Ningún par adicional superó este criterio. Si solo se puede explicar un centro, sustituir su posición por el ajuste y bloquearlo para evitar reutilización.
3. Para candidatos independientes, si hay vecinos a menos de 10 cm se requieren dos imágenes simultáneas con detecciones separadas de cada vecino. De los 39 candidatos, dos sustituyen posiciones en peras, tres quedan ambiguos y 34 son posibles altas.
4. La variante cerca repite la búsqueda sin el descarte previo a 5,5 cm de un centro original. Conserva la separación entre candidatos recuperados. Se examinan 99 propuestas, tres sustituyen posiciones, cinco quedan ambiguas y 91 son posibles altas.

La variante amplia acepta todas las altas posibles. Las demás exigen error mediano de reproyección normalizado ≤0,5 y separación angular ≥30°. Selectiva exige confianza mediana ≥0,50, alta ≥0,60 y multivista ≥0,50 con al menos ocho vistas. Las decisiones no usan etiquetas reales.

## Validación

Al elegir entre las 19 variantes por menor error medio en tres árboles, desempatando por más parejas y por orden de ejecución, el error reservado medio es 7,29 %. Para limón se elige alta_cerca (189), para manzana selectiva_cerca (194), para naranja sustituir_60 (179) y para pera multivista_cerca (163). La búsqueda es exploratoria. No hay evidencia suficiente para adoptar el 5,05 % como mejora generalizable.

Ejecutar `python analysis/sustitucion_rf.py` desde la raíz con las cachés y posiciones refinadas. [CSV de las 76 evaluaciones](sustitucion_rf.csv). El contador de referencia permanece intacto.
