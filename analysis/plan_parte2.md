# Parte 2 · Contar cada fruta una vez

**Primera decisión.** Reutilizar el detector de la Parte 1, decidir la especie por árbol y reconstruir centros 3D con las cámaras dadas. Antes de entrenar, medir cuántas frutas distintas llega a detectar el modelo al menos una vez. Este documento propone experimentos. Los umbrales son puntos de partida, pendientes de validación.

## Qué determina el resultado

Según el [enunciado, §§2–4](../Final%20Project.%20Part%202.pdf), cada árbol contiene una sola especie, las poses son exactas y la cámara completa una vuelta. Cada fruta cuenta una vez, aunque solo se vea en una imagen. El error oficial por árbol es la suma de las diferencias absolutas entre predicción y referencia de las cuatro especies, dividida por el total real. Se promedian los árboles con igual peso. Acertar la cantidad y confundir la especie da un error de 2.

Por eso propongo votar la especie antes de contar. Para cada imagen con detecciones de confianza ≥ 0,7, sumar las confianzas por clase y normalizar por la suma de las cuatro. Promediar los vectores por imagen y elegir el máximo. Si ninguna imagen supera el corte, repetir con todas las detecciones disponibles. Si no hay ninguna, devolver cuatro ceros. Registrar el margen entre las dos primeras clases. Para asociar, conservar también observaciones de clase discrepante y asignar el total a la especie ganadora.

## Qué muestran los datos

Ejecutar `python analysis/visibilidad_parte2.py` desde la raíz. El [script](visibilidad_parte2.py) agrupa por `fruit_id` las máscaras con área ≥ 20 píxeles y verifica cada resultado contra `frames_visible` y los [totales oficiales](../fruits_part2/train/counts.json). Son medidas de visibilidad anotada, previas a ejecutar el detector.

| Secuencia | Frutas | Máximo en una imagen | Visibles en 119 y 0 | Solo 1–2 vistas | Perdidas con paso 2 | Perdidas con paso 3 |
|---|---:|---:|---:|---:|---:|---:|
| 01 · limón | 194 | 84 | 61 | 1 | 0 / 0 | 0 / 1 / 0 |
| 02 · manzana | 181 | 107 | 52 | 0 | 0 / 0 | 0 / 0 / 0 |
| 03 · naranja | 212 | 75 | 52 | 4 | 1 / 1 | 0 / 1 / 4 |
| 04 · pera | 157 | 87 | 62 | 0 | 0 / 0 | 0 / 0 / 0 |

Cada barra separa distintos fotogramas de inicio, desde 0 hasta paso menos uno. Una fruta se pierde si ninguna vista seleccionada alcanza el umbral. Por ejemplo, la naranja 1049 tiene siete máscaras, pero solo una alcanza 20 píxeles. Usar todas las anotaciones sin filtrar ocultaría ese riesgo.

**Prioridad experimental.** Procesar las 120 vistas y reutilizar las detecciones para simular los saltos con todos los desfases. Comparar primero el seguimiento con y sin cierre de vuelta, porque 227 de 744 frutas aparecen en ambos extremos. Después probar el rescate de observaciones aisladas. Con etiquetas ideales solo cinco frutas tienen menos de tres vistas, pero el detector puede dejar muchas más en esa situación. Como cada especie está representada por un único árbol, evitar ajustar umbrales específicos por especie.

## Orden de trabajo

### 1. Medir cobertura y coste

Partir del [Mask R-CNN de la entrega](../entrega/team_3/README.md) y de su [carga local](../entrega/team_3/main.py). Cargar una sola vez. Procesar las imágenes en el orden de `cameras.json`. Conservar por detección el fotograma, la clase, la confianza, la caja y el centro de máscara en píxeles originales. Comparar el centro de la caja con el centroide de máscara frente a la proyección del centro físico anotado. Medir la mediana y el percentil 90 del desplazamiento por tamaño visible. Las oclusiones pueden desplazar ambos estimadores.

En desarrollo, emparejar máscaras predichas y anotadas de cada imagen sin exigir igualdad de especie. Maximizar la suma de IoU con [asignación uno a uno de SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html), dando peso cero a IoU < 0,5 e ignorando los pares de peso cero. Repetir a 0,3 como diagnóstico de fragmentos. Calcular qué fracción de los `fruit_id` tiene 0, 1, 2 o ≥3 aciertos. Separar frutos visibles en 1–2, 3–10 y >10 vistas. Si muchos tienen cero aciertos, priorizar el detector o bajar su filtro interno antes de ajustar la triangulación.

### 2. Construir dos referencias sencillas

* **Una vista.** Tomar el máximo de detecciones por imagen sobre el corte de confianza, con la especie votada. Sirve para cuantificar la mejora al integrar vistas ([enunciado, §2.4](../Final%20Project.%20Part%202.pdf)).
* **Seguimiento 2D.** Inspirado en [Liu et al., Robust Fruit Counting](https://arxiv.org/abs/1804.00307), predecir el siguiente centro por velocidad constante entre las dos últimas observaciones, o velocidad cero al inicio. Asignar por distancia al centro predicho dividida por el diámetro medio de las cajas, usando como diámetro la raíz cuadrada del área. Añadir una columna ficticia por trayectoria con coste 1,5 para permitir ausencias. Dejar abiertas las trayectorias dos imágenes sin coincidencia. Contar las de tres o más observaciones. Registrar cuántas empiezan o terminan en la frontera de la vuelta.

### 3. Reconstruir y reunir trayectorias

[Liu et al.](https://arxiv.org/abs/1811.01417) relacionan observaciones con puntos 3D para recuperar identidades tras oclusiones. Aquí podemos omitir la estimación de poses. Esta adaptación usa el [modelo de cámara del enunciado, §2.2](../Final%20Project.%20Part%202.pdf).

1. Para cada pose cámara a mundo `[R|t]`, formar el rayo unitario `d = normalizar(R @ inv(K) @ [u,v,1])` con origen `t`. Proyectar un candidato `X` mediante `q = R.T @ (X-t)` y `p = (K @ q)[:2] / q[2]`. Exigir profundidad positiva en cada vista que lo respalde.
2. Elegir pares de la misma trayectoria separados al menos 5° entre rayos y lejos de la antiparalelidad. Apilar para cada vista `A = I - d dᵀ` y `b = A @ t`. Resolver `A X ≈ b` con [numpy.linalg.lstsq](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html). Cada residuo es la componente perpendicular al rayo. Rechazar rango inferior a tres. Probar primero los pares con mayor norma del producto vectorial.
3. Reproyectar y elegir el candidato con más vistas compatibles, desempatando por menor error mediano. Probar una tolerancia de `max(3 px, 0,35 × diámetro)`. Refinar solo el centro 3D con [least_squares y pérdida soft_l1](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) sobre residuos de reproyección divididos por la tolerancia. Mantener fijas las cámaras.
4. Proyectar cada centro en toda la vuelta, incluida la transición 119→0. Reasignar por imagen con coste de reproyección normalizado y opción de ausencia de coste 1. Admitir como máximo una detección por centro y una identidad por detección. La falta de observación puede ser una oclusión. Fusionar dos hipótesis solo si el ajuste conjunto conserva sus apoyos y nunca explican dos detecciones distintas simultáneas. Así se protege a las frutas vecinas.
5. Examinar los restos. Comparar exigir tres vistas frente a admitir pares con suficiente ángulo y confianza ≥ 0,7 en ambas. Evaluar por separado añadir detecciones aisladas ≥ 0,95 que no coincidan con ninguna reproyección. Una sola vista deja indeterminada la profundidad. Conservar esta variante únicamente si mejora la validación interna. Evitar multiplicadores ajustados al total conocido ([enunciado, §4.1](../Final%20Project.%20Part%202.pdf)).

## Protocolo reproducible

Usar cuatro particiones, reservando cada vez un árbol entero. Dentro de los tres restantes comparar variantes dejando uno fuera por turno si hay entrenamiento. Ajustar cortes solo dentro de esos tres y congelarlos antes de evaluar el cuarto. Si se retoca el método tras consultar los cuatro resultados, declararlos exploratorios. Con tan pocos árboles, publicar también los errores individuales ([enunciado, §4.1](../Final%20Project.%20Part%202.pdf)).

| Prueba | Entrada y procedimiento | Comprobación |
|---|---|---|
| Geometría | Proyectar en doble precisión centros de `fruits.json` en vistas anotadas con separación de rayos entre 5° y 175°. Triangular con identidad conocida. | Error 3D < 0,00001 m en datos sin ruido. Descartar pares degenerados. |
| Asociación ideal | Proyectar esos mismos centros en vistas visibles, retirar las identidades y ejecutar la asociación. | Contar identidades fragmentadas y trayectorias que mezclan identidades. |
| Oclusión | Sustituir proyecciones por centroides de máscaras reales. Repetir ocultando los fotogramas 30–39 y rotando el inicio 60 posiciones junto con las poses. | Medir el cambio de recuento y revisar duplicados en el cierre. |
| Extremo a extremo | Fijar pesos y detecciones. Comparar máximo, 2D, 3D, 3D con pares y 3D con aisladas. Probar cortes 0,3 y 0,7 si el detector los permite. | Seleccionar por menor `count_error` interno y, en empate, menor tiempo. |
| Presupuesto | Repetir con paso 1, 2 y 3, comenzando en 0. Medir carga, inferencia, asociación, memoria y escritura. | Estimar carga + 8 × tiempo del árbol más lento sin carga. Confirmar con el comprobador. |

Guardar versión del código, identificador de pesos, parámetros, semilla 42, dispositivo y predicciones de cada partición. Reunir únicamente predicciones de árboles reservados en una lista JSON. Informar de `count_error`, `total_error`, `bias`, `species_accuracy` y tiempos. Una diferencia grande entre los dos primeros apunta a clasificación. Si el sesgo es positivo, revisar fragmentaciones y falsos positivos. Si es negativo, revisar cobertura y fusiones ([enunciado, §4.2](../Final%20Project.%20Part%202.pdf)).

## Comprobación de entrega

Comandos previstos tras implementar `count`. Desde la raíz, definir `KIT` como ruta absoluta al kit oficial de **Parte 2**. La ejecución sobre todo train comprueba la integración. Para puntuar validación usar el JSON reunido de las cuatro particiones.

```powershell
Push-Location entrega/team_3
python main.py count --input ../../fruits_part2/train --output ../../pred_train.json --device cuda
Pop-Location
python "$KIT/evaluate.py" --gt fruits_part2/train/counts.json --pred pred_train.json
python "$KIT/evaluate.py" --gt fruits_part2/train/counts.json --pred pred_validacion.json
python "$KIT/check_submission.py" entrega/team_3 --data fruits_part2/train --sequences 1 2 3 4
```

Repetir la inferencia sin red sobre una copia que solo contenga `sequences.json`, imágenes y cámaras. Comprobar salida 0, una fila por secuencia y categoría, enteros no negativos y conservación de `detect`. Si se usa SciPy, fijar su versión en los requisitos de la entrega. Documentar en el README pesos, entrenamiento, cambios, validación y fuentes.

El [enunciado, §§3 y 5](../Final%20Project.%20Part%202.pdf) fija Python 3.12, Ubuntu 24.04, RTX 2060 de 6 GB, 4 núcleos, 12 GB de RAM y 60 minutos para 960 imágenes, incluida la carga. El presupuesto medio es 3,75 s por imagen. Escribir solo el resultado y temporales en `/tmp`. El paquete completo debe ocupar como máximo 500 MB, sin datos, entornos ni cachés.
