# Recuperación de frutas con detecciones de baja confianza

El círculo con seis vistas y doble respaldo débil reduce el error medio observado de 6,20 % a 6,08 %. Aumentan en tres las coincidencias espaciales y en nueve los centros sin pareja. Mantener la referencia sin recuperación como opción predeterminada hasta validar la regla en otros árboles.

## Comparativa

| Centro y vistas | Regla | Limón (194) | Manzana (181) | Naranja (212) | Pera (157) | Error medio | Pares ≤5 cm |
|---|---|---:|---:|---:|---:|---:|---:|
| Caja 5 | Base |189|199|189|160|6,32 %|592|
| Caja 5 | Una |193|204|193|170|7,62 %|593|
| Caja 5 | Dos |196|207|196|177|8,92 %|594|
| Caja 5 | Doble |190|205|192|171|8,42 %|594|
| Caja 5 | Todo |506|397|326|503|138,58 %|608|
| Círculo 6 | Base |185|187|179|159|6,20 %|597|
| Círculo 6 | Una |189|188|185|167|6,39 %|599|
| Círculo 6 | Dos |191|192|187|169|6,76 %|601|
| Círculo 6 | Doble |189|189|182|162|6,08 %|600|
| Círculo 6 | Todo |459|392|311|436|119,39 %|611|

Se utilizan las 480 imágenes de RF-DETR, con 25.939 detecciones fuertes (≥0,30) y 50.142 débiles (≥0,05 y <0,30). La fusión conjunta sigue a 100 mm y el voto de especie usa solo las fuertes. Ambas bases reproducen los recuentos y parejas del [experimento anterior](centros_rf.md).

- **Base** solo acepta centros con el mínimo de vistas fuertes.
- **Una** permite sustituir una vista fuerte por una débil.
- **Dos** permite sustituir hasta dos, a razón de una débil por cada fuerte ausente.
- **Doble** admite hasta dos ausencias y exige dos vistas débiles distintas por cada ausencia. Para círculo, un centro con cinco fuertes necesita dos débiles y uno con cuatro necesita cuatro.
- **Todo** vuelve a ejecutar seguimiento y triangulación con todas las máscaras desde 0,05. Esta variante permite que las débiles generen centros nuevos.

Las tres reglas de recuperación conservan las posiciones estimadas con detecciones fuertes. Reproyectan los candidatos en cada vista y asignan las máscaras débiles uno a uno por distancia normalizada, con profundidad positiva y tolerancia máxima entre 3 píxeles y el 35 % del diámetro de caja. Se excluyen máscaras compatibles con centros ya observados en la imagen. Solo se añade evidencia en fotogramas distintos. Las identidades reales se usan exclusivamente al evaluar.

## Interpretación y validación

El círculo con doble respaldo añade cuatro centros en limón, dos en manzana, tres en naranja y tres en pera. Las coincidencias a 5 cm cambian en +2, 0, 0 y +1 respectivamente. El déficit de naranja disminuye sin localizar más frutas dentro de esa tolerancia. En manzana y pera aumenta el exceso. Los centros sin pareja pasan de 113 a 122 y las frutas sin pareja de 147 a 144.

Se elige por menor error medio en tres árboles, desempatando por más coincidencias espaciales, y se evalúa el cuarto. El error reservado es 7,91 % al seleccionar regla para caja, 7,75 % para círculo y 9,13 % al elegir también la configuración. Estas cifras evalúan la selección de reglas. El 6,08 % corresponde a la mejor regla fija observada en los cuatro árboles. Con una secuencia por especie, la pequeña mejora no acredita generalización.

Ejecutar `python analysis/recuperacion_rf.py` desde la raíz con el entorno de la prueba de centros, la caché RF-DETR y centros_rf.csv. [Resultados completos](recuperacion_rf.csv).
