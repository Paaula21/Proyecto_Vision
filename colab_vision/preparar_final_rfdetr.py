"""Genera el cuaderno y ZIP del entrenamiento final RF-DETR sobre las 200 fotos."""

import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile

from preparar_plan_competicion import ROOT, SOURCES, cell
from preparar_piloto_rfdetr import pilot_notebook


def final_notebook():
    original = pilot_notebook()
    mount = original['cells'][1]
    setup = ''.join(original['cells'][2]['source'])
    setup = setup.replace('g3_piloto_rfdetr_codigo_v1.zip', 'g3_rfdetr_final_200_codigo_v1.zip')
    setup = setup.replace('/content/g3_piloto_rfdetr', '/content/g3_rfdetr_final_200')
    setup = setup.replace('test_piloto_rfdetr.py', 'test_final_rfdetr.py')
    data = ''.join(original['cells'][3]['source']).split('SPLITS =')[0]
    cells = [cell('markdown', '''# g3 · Entrenamiento final RF-DETR · 200 imágenes

Activa **GPU T4** y ejecuta las celdas en orden. Se entrena un único modelo con
las 200 imágenes originales y las cuatro especies. Se conserva la receta del
piloto y el calendario de 20 épocas, deteniéndose al completar la época 10.
No se ejecuta la validación pendiente de manzana y limón.

**Estimación en tu T4: 45–55 minutos de entrenamiento y 10–20 minutos para
predicciones, métricas y empaquetado.** Puede variar. Hay un presupuesto de
65 minutos por intento de entrenamiento; si no completa 10 épocas lo indica.

Los resultados van a `colab_vision/resultados/g3_rfdetr_final_200_v1`.
Se conservan los pesos y resultados anteriores. Guarda checkpoints en las épocas
5 y 10; una desconexión puede obligar a repetir desde el último hito.

**Las métricas nuevas son de entrenamiento**, obtenidas sobre las mismas 200
imágenes usadas para entrenar y ajustar el calibrador. No miden generalización
ni permiten afirmar que se supera al primero del ranking.
'''), mount, cell('code', setup), cell('code', data+'''
OUT = BASE / 'resultados/g3_rfdetr_final_200_v1'
DATASET = Path('/content/g3_rf_final_200_datos')
CODE_ARCHIVE = BASE / 'g3_rfdetr_final_200_codigo_v1.zip'
os.environ['RF_HOME'] = '/content/g3_rf_weights'
Path(os.environ['RF_HOME']).mkdir(exist_ok=True)

def run(*arguments):
    with subprocess.Popen([sys.executable, '-u', *map(str, arguments)], cwd=WORK,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, arguments)

COMMON = ['--data', DATA, '--dataset', DATASET, '--output', OUT,
          '--code-archive', CODE_ARCHIVE, '--device', 'cuda']
print('Listo: 200 imágenes, salida nueva:', OUT, flush=True)
'''), cell('markdown', '''## 1. Entrenar el modelo final · aproximadamente 45–55 minutos

Verás mensajes cada 25 lotes y un resumen al terminar cada época. Guarda
`training/epoch_010.pth` y un historial de pérdida y tiempo. Esta celda no
calcula AP por época: el AP se extrae en la siguiente, tras congelar el modelo.
El modelo final parte de los pesos COCO y aprende con las cuatro especies.
'''), cell('code', "run('-m', 'analysis.entrenar_final_rfdetr', 'train', *COMMON)\n"),
        cell('markdown', '''## 2. Extraer métricas, medir y crear el ZIP · aproximadamente 10–20 minutos

Realiza dos pasadas sobre las 200 fotos: primero obtiene scores originales y
ajusta el calibrador; después ejecuta el detector completo con calibración.
Cada pasada bloquea la red en un proceso nuevo y muestra progreso cada 10 fotos.
El evaluador original calcula AP, AP50, AP75, AP por fruta, AP agnóstico, accuracy
y AP pequeño/mediano/grande. Son métricas de entrenamiento, también tras calibrar.

Guarda JSON, CSV, un informe legible y `team_g3.zip`, con los pesos y el código.
Mide tiempo total y memoria en esta T4 y comprueba el límite de tamaño de 500 MB.
La instalación limpia con Python 3.12 y la RTX 2060 del profesor siguen pendientes
de verificar. Los 20 minutos del enunciado se refieren a la detección del test.
'''), cell('code', "run('-m', 'analysis.entrenar_final_rfdetr', 'report', *COMMON)\n"),
        cell('markdown', '## 3. Ver el resultado · unos segundos\n'), cell('code', '''from IPython.display import display, Markdown
display(Markdown((OUT / 'informe_entrenamiento.md').read_text()))
status = json.loads((OUT / 'estado_entrega.json').read_text())
print('Modelo entrenado con:', status['training_images'], 'imágenes; época:', status['training_epoch'])
print('Tiempo total para las 200 fotos:', round(status['profile']['wall_seconds_including_python_imports'], 1), 's')
print('Pasa la estimación conservadora de recursos:', status['passes_estimated_resource_limits'])
print('Instalación limpia verificada:', status['clean_install_verified'])
print('ZIP:', OUT / 'team_g3.zip')
print('Pesos:', OUT / 'training/epoch_010.pth')
print('Métricas:', OUT / 'metricas_entrenamiento.csv')
print('Comparte la salida de esta celda y estado_entrega.json para revisar antes de entregar.')
''')]
    original['cells'] = cells
    original['metadata']['colab']['name'] = 'g3_rfdetr_final_200.ipynb'
    for index, content in enumerate(cells):
        content['id'] = f'finalrf-{index:02d}'
        if content['cell_type'] == 'code':
            compile(''.join(content['source']), f'cell-{index}', 'exec')
    return original


def main():
    output = ROOT / '.artifacts/rfdetr_final_200'
    output.mkdir(parents=True, exist_ok=True)
    paths = [*SOURCES, 'analysis/piloto_rfdetr.py', 'analysis/entrenar_final_rfdetr.py',
             'analysis/recortes_entrenamiento_rfdetr.py',
             'src/rfdetr_inference.py', 'colab_vision/rfdetr_entrega_main.py',
             'analysis/entrenamiento_final_rfdetr.md', 'tests/test_final_rfdetr.py']
    checksums = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}
    archive_path = output / 'g3_rfdetr_final_200_codigo_v1.zip'
    with ZipFile(archive_path, 'w', compression=ZIP_DEFLATED) as archive:
        for name in paths:
            archive.write(ROOT / name, name)
        archive.writestr('manifest.json', json.dumps({'files': checksums}, indent=2))
    path = ROOT / 'colab_vision/g3_rfdetr_final_200.ipynb'
    path.write_text(json.dumps(final_notebook(), indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    (output / path.name).write_bytes(path.read_bytes())
    print(archive_path)
    print(path)


if __name__ == '__main__':
    main()
