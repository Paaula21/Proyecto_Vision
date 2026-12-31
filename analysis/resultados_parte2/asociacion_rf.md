# Asociación de tramos tras oclusiones

La segunda fusión con acuerdo del 60 % da el mejor conteo observado, 5,88 % frente a 6,20 %. La diferencia procede solo de dos centros menos en peras. La mejor combinación por conteo que además recupera tramos obtiene 6,44 % y localiza seis frutas más que la referencia. Conservar ambas como pruebas experimentales.

| Árbol | Real | Ref. | Fusión 60 % | Fusión + alta | Fusión + amplia | Parejas a 5 cm ref. → fusión + alta |
|---|---:|---:|---:|---:|---:|---:|
| Limón |194|185|185|185|192|160 → 160|
| Manzana |181|187|187|187|199|166 → 166|
| Naranja |212|179|179|181|186|158 → 159|
| Pera |157|159|157|162|169|121 → 126|
| Error medio | |6,20 %|5,88 %|6,44 %|7,72 %| |

| Variante | Centros | Parejas | Sin pareja | Frutas ausentes | Error |
|---|---:|---:|---:|---:|---:|
| Referencia o fusión 80 % |710|605|105|139|6,20 %|
| Fusión 60 % |708|606|102|138|5,88 %|
| Recuperación amplia |749|625|124|119|8,20 %|
| Fusión 60 % + amplia |746|625|121|119|7,72 %|
| Fusión 60 % + ocho vistas |730|622|108|122|7,29 %|
| Fusión 60 % + confianza |726|620|106|124|7,00 %|
| Fusión 60 % + alta |715|611|104|133|6,44 %|

Las parejas se recalculan a ≤5 cm mediante asignación uno a uno. Son un diagnóstico espacial. Un centro sin pareja puede estar desplazado, duplicado o corresponder a una falsa detección. El error oficial pondera los cuatro árboles por igual. En peras, la combinación alta gana cinco coincidencias y empeora el recuento en tres unidades. El siguiente paso más útil es revisar si los candidatos recuperados deberían reemplazar centros desplazados antes de añadirlos.

## Procedimiento

1. Cargar los [710 centros refinados](posiciones_rf.csv) de búsqueda y las máscaras RF-DETR ≥0,30. Reasignar los círculos mínimos por reproyección exclusiva en cada fotograma. Reproducir los cuatro recuentos y las 605 parejas originales.
2. Examinar centros dentro de 15 cm con al menos tres apoyos cada uno, sin observaciones simultáneas. Ajustar un centro común con pérdida robusta. Exigir que explique al menos el 80 % o el 60 % de cada grupo. El criterio del 80 % no fusionó ningún par.
3. Formar tramos de dos o más detecciones libres. Enlazar tramos con al menos dos imágenes intermedias, separación de rayos entre 10° y 170° y distancia entre rayos inferior a 4 cm. Revisar extremos, ajustar por reproyección y exigir al menos dos apoyos por tramo y seis vistas distintas en total. El hueco temporal es un indicio de oclusión, sin prueba de su causa física.
4. Priorizar mayor soporte y menor error. No reutilizar detecciones y guardar 5,5 cm de separación. La variante amplia acepta los candidatos anteriores. La estricta exige mediana del error normalizado ≤0,5. Sobre la estricta se prueban ocho vistas, confianza mediana ≥0,50, separación angular ≥30°, ambas condiciones (consenso) o separación ≥30° y confianza mediana ≥0,60 (alta). La separación de 30° por sí sola no cambió los resultados. Se comparan con y sin fusión al 60 %.

## Validación

Eligiendo entre las 17 configuraciones por menor error medio en tres árboles, después por más coincidencias espaciales y por orden de ejecución, el error sobre los árboles reservados es 7,63 %. Para limón, manzana y naranja se seleccionó fusión 60 %. Para pera se eligió recuperación por confianza sin fusión y se contaron 168. Las variantes se exploraron sobre estas cuatro secuencias. La ventaja del 5,88 % no está demostrada en árboles nuevos.

Ejecutar `python analysis/asociacion_rf.py` desde la raíz con el entorno de la prueba de profundidad y las cachés locales. [CSV de las 68 evaluaciones](asociacion_rf.csv). Los centros originales y el contador de referencia permanecen intactos.
