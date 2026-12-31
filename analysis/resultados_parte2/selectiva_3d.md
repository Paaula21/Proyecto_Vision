# Clasificación selectiva de candidatos 3D

Mantener el híbrido fijo para conteo. Ninguna regla mejora su 4,07 %. La mejor variante que cambia decisiones es Random Forest entrenado solo en candidatos ambiguos. Obtiene 4,11 %, reduce los centros sin pareja de 92 a 80 y pierde una localización de las 647 originales.

## Predicciones externas por árbol

Entrenamiento solo con ambiguos y umbrales elegidos dentro de cada partición. El acuerdo requiere que ambos modelos pidan la misma acción.

| Árbol | Real | Híbrido | Random Forest | Gradient Boosting | Acuerdo |
|---|---:|---:|---:|---:|---:|
| Limón |194|194|190|190|190|
| Manzana |181|187|181|185|182|
| Naranja |212|194|191|192|192|
| Pera |157|164|164|166|164|
| Error medio | |4,07 %|4,11 %|4,86 %|4,13 %|

Random Forest descarta cuatro limones, seis manzanas y tres naranjas. Corrige el exceso del manzano, pero aumenta el déficit de los cítricos. No añade centros. Las coincidencias a 5 cm pasan de 161 a 160 en limón y se mantienen en los demás árboles. El acierto exacto de cantidad en el manzano incluye seis centros sin pareja y seis omisiones.

## Comparación de reglas

| Entrenamiento | Regla | Error fijo | Error con selección interna | Altas / bajas internas | Parejas / centros sin pareja internos |
|---|---|---:|---:|---:|---:|
| Todos | Random Forest |4,07 %|4,93 %|3 / 3|647 / 92|
| Todos | Gradient Boosting |4,60 %|4,95 %|2 / 7|646 / 88|
| Todos | Acuerdo |4,07 %|4,80 %|3 / 2|647 / 93|
| Ambiguos | Random Forest |4,16 %|4,11 %|0 / 13|646 / 80|
| Ambiguos | Gradient Boosting |4,66 %|4,86 %|2 / 8|647 / 86|
| Ambiguos | Acuerdo |4,19 %|4,13 %|0 / 11|646 / 82|

Los empates con la referencia en la columna fija corresponden a cero cambios. La comparación entre modos de entrenamiento es exploratoria. Se probó entrenar solo con ambiguos tras inspeccionar los resultados del primer modo.

## Protocolo

- Se conservan automáticamente los 673 centros que el híbrido formó emparejando las dos reconstrucciones a ≤10 cm, sin consultar probabilidades. Se verifican sus coordenadas contra las medias originales. El acuerdo geométrico no certifica que sean frutas reales.
- Se revisan 66 centros exclusivos aceptados por el híbrido y 586 propuestas volumétricas externas. Se reutilizan las [18 características, etiquetas y modelos](clasificacion_3d.md). Los 652 candidatos revisables son los únicos que reciben puntuación. La segunda variante también excluye los protegidos del entrenamiento.
- Se descarta un centro revisable del híbrido si su probabilidad es inferior al corte bajo. Se añade uno externo si alcanza el corte alto. En el resto de casos se mantiene la decisión inicial. Los cortes fijos son 0,15 y 0,75.
- Se reserva un árbol completo y se entrenan los modelos en los otros tres. Para elegir los cortes, se generan predicciones internas entrenando en dos y validando en el tercero por turnos. Se prueban 42 pares de límites, con corte bajo de 0,05 a 0,30 en pasos de 0,05 y alto de 0,50, 0,60, 0,70, 0,75, 0,80, 0,90 o 0,95. Se minimiza el error medio interno, desempatando por menos cambios y proximidad a los cortes fijos.
- El error oficial se promedia por árbol. Se recalculan las parejas espaciales uno a uno a 5 cm. Se comprobaron los 56 recuentos exportados y la conservación de todos los centros protegidos.

La validación deja fuera cada árbol para entrenar y ajustar el clasificador. El híbrido y el generador de candidatos se eligieron previamente usando las cuatro secuencias. El 4,07 % es la referencia fija observada. El 6,04 % anterior evalúa la selección entre reglas híbridas. Ninguno de estos ensayos mide el sistema completo en árboles independientes.

Ejecutar python analysis/selectiva_3d.py con el entorno de clasificación y las cachés del híbrido y volumen. [Métricas con todos](selectiva_3d.csv) · [Métricas solo con ambiguos](selectiva_3d_ambiguos.csv) · [Decisiones con todos](decisiones_selectivas.csv) · [Decisiones solo con ambiguos](decisiones_selectivas_ambiguos.csv). Las probabilidades vacías identifican centros protegidos. El contador de entrega no cambia.
