"""Genera el piloto RF-DETR independiente, sin alterar los experimentos anteriores."""

import hashlib
import json
from zipfile import ZIP_DEFLATED, ZipFile

from preparar_plan_competicion import ROOT, SOURCES, cell, notebook


def pilot_notebook():
    original = notebook()
    cells = [cell("markdown", """# g3 · Piloto RF-DETR-Seg Small

Activa **GPU T4** y ejecuta las celdas en orden. Prueba otra arquitectura de
segmentación con pesos COCO, sobre pera y naranja, los dos árboles más difíciles.
Conserva las máscaras originales RLE, incluidas sus partes separadas.

**Presupuesto orientativo: 1–2 horas en T4, pendiente de la primera medición.**
Cada entrenamiento dispone de hasta 35 minutos y 20 épocas; después se evalúa
una época común (5, 10 o 20). Si faltan épocas, el informe lo indica. La evaluación
y el ajuste del calibrador requieren predicciones de 400 fotos en total.

El límite de **20 minutos del enunciado corresponde a la inferencia de la entrega**,
incluida la carga del modelo; el entrenamiento puede durar más. Primero se mide
la carga, inferencia con cinco vistas y memoria. El piloto se detiene antes de
entrenar si la estimación para 200 fotos, multiplicada por dos, supera 20 minutos,
o la memoria reservada supera 5 GiB. Ese margen en T4 no garantiza el tiempo en
la RTX 2060 de 6 GB del profesor. El número real de fotos del test sigue pendiente.

Resultados nuevos: `colab_vision/resultados/g3_piloto_rfdetr_v1`.
No modifica los pesos ni resultados anteriores. El piloto mide AP agnóstico de
desarrollo en dos árboles; no es el AP del ranking. Una mejora no está garantizada.
"""), cell("code", """from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import subprocess, sys, json, zipfile, hashlib, shutil, os
import torch, torchvision
assert torch.cuda.is_available(), 'Activa GPU T4 antes de continuar'
print('GPU:', torch.cuda.get_device_name(), 'torch:', torch.__version__, 'torchvision:', torchvision.__version__, flush=True)
# Impide que pip sustituya el par torch/torchvision del entorno.
constraints = Path('/content/g3_rf_constraints.txt')
constraints.write_text(f'torch=={torch.__version__}\\ntorchvision=={torchvision.__version__}\\n')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-c', str(constraints),
                'rfdetr[train]==1.13.0', 'pycocotools==2.0.11'], check=True)
print('Dependencias instaladas; el proceso del piloto las importará por primera vez.', flush=True)
"""), cell("code", """# Solo si la detección automática falla, pega aquí la ruta visible en Colab.
BASE_OVERRIDE = ''
my_drive = Path('/content/drive/MyDrive')
folder_id = '1tMLlf7OV3pSo39up-1NR2lETmEm3Qsks'
required_zip = 'g3_piloto_rfdetr_codigo_v1.zip'
candidates = [Path(BASE_OVERRIDE)] if BASE_OVERRIDE else [
    my_drive / 'colab_vision',
    Path('/content/drive/.shortcut-targets-by-id') / folder_id / 'colab_vision',
    *my_drive.glob('*/colab_vision'),
]
matches = list(dict.fromkeys(p.resolve() for p in candidates if (p / required_zip).is_file()))
if len(matches) != 1:
    print('Carpetas en Mi unidad:', [p.name for p in my_drive.iterdir() if p.is_dir()][:40])
    raise RuntimeError('No encuentro una única colab_vision con el ZIP nuevo. Si es compartida, añade un acceso directo en Mi unidad y vuelve a montar Drive, o escribe BASE_OVERRIDE.')
BASE = matches[0]
print('Carpeta utilizada:', BASE, flush=True)
WORK = Path('/content/g3_piloto_rfdetr')
WORK.mkdir(exist_ok=True)
with zipfile.ZipFile(BASE / required_zip) as archive:
    archive.extractall(WORK)
manifest = json.loads((WORK / 'manifest.json').read_text())
for name, checksum in manifest['files'].items():
    assert hashlib.sha256((WORK / name).read_bytes()).hexdigest() == checksum, name
os.chdir(WORK)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_piloto_rfdetr.py', '-v'], check=True)
print('Código y pruebas verificados', flush=True)
"""), cell("code", "".join(original['cells'][3]['source']).split('RUNS =')[0] + """
BASELINE = BASE / 'resultados/g3_plan_competicion_v1/fase2_epocas_originales/ep8/comparacion.json'
assert BASELINE.is_file(), f'Falta la referencia de 8 épocas: {BASELINE}'
assert json.loads(BASELINE.read_text()).get('complete'), 'La referencia debe tener los cuatro árboles completos'
OUT = BASE / 'resultados/g3_piloto_rfdetr_v1'
DATASETS = Path('/content/g3_rf_datasets')
# Solo los pesos preentrenados y datos temporales se guardan en el disco local.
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

print('Datos y referencia listos. La próxima celda inicia el piloto.', flush=True)
"""), cell("markdown", """## Ejecutar el piloto

Primero verás el perfil inicial. Después, mensajes al empezar cada época y cada
25 lotes; durante la evaluación, cada 10 fotos con una estimación restante.
Cada árbol reserva sus 50 fotos para evaluar y usa solo las otras 150 para
entrenar y ajustar el calibrador. No se usa la especie reservada para entrenar.

Se guardan pesos por época y estados de reanudación en los hitos 5/10/20.
Ante una desconexión se puede retroceder al último hito, con el mismo código y
runtime. Si cambia el protocolo, usa una carpeta de salida nueva.

El criterio de interés es ganar al menos **0,03 AP absoluto** de media sobre
los mismos dos árboles de la referencia, mejorar AP pequeño y ganar en ambos.
Una señal positiva justificaría entrenar y validar los otros dos árboles; aún
habría que preparar y medir el paquete final de menos de 500 MB, sin Internet.
"""), cell("code", """run('-m', 'analysis.piloto_rfdetr', '--data', DATA, '--splits', SPLITS,
    '--baseline', BASELINE, '--output', OUT, '--datasets', DATASETS,
    '--resolution', 768, '--epochs', 20, '--minutes-per-fold', 35,
    '--test-images', 200, '--device', 'cuda')
"""), cell("code", """report = json.loads((OUT / 'conclusion.json').read_text())
messages = {
    'promising_pilot': 'Mejora clara en el piloto de dos árboles. Falta validar los otros dos y preparar la entrega.',
    'no_clear_gain': 'No hay una mejora clara con esta receta tras las 20 épocas.',
    'inconclusive_training_budget': 'Presupuesto de entrenamiento insuficiente para concluir.',
    'inconclusive_resources': 'No pasa el margen de recursos después de entrenar.',
    'initial_resource_gate_failed': 'Detenido antes de entrenar: no pasa el margen inicial de tiempo o memoria.',
}
print(messages.get(report['status'], report['status']))
print('Época común:', report.get('epoch'))
for key, row in report.get('folds', {}).items():
    if row.get('status') == 'evaluated':
        print('Árbol', key, 'AP sin calibrar:', row['raw']['AP_agnostic'],
              'AP calibrado:', row['calibrated']['AP_agnostic'])
print('Media referencia (solo pera/naranja):', report.get('baseline'))
print('Media candidata (solo pera/naranja):', report.get('candidate'))
print('Diferencia:', report.get('delta'))
print('Resultados guardados en:', OUT)
""")]
    result = {**original, 'cells': cells}
    result['metadata']['colab']['name'] = 'g3_piloto_rfdetr.ipynb'
    for index, content in enumerate(cells):
        content['id'] = f'rfpilot-{index:02d}'
        if content['cell_type'] == 'code':
            compile(''.join(content['source']), f'cell-{index}', 'exec')
    return result


def main():
    output = ROOT / '.artifacts/piloto_rfdetr'
    output.mkdir(parents=True, exist_ok=True)
    paths = [*SOURCES, 'analysis/piloto_rfdetr.py', 'tests/test_piloto_rfdetr.py', 'analysis/piloto_rfdetr.md']
    checksums = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}
    archive_path = output / 'g3_piloto_rfdetr_codigo_v1.zip'
    with ZipFile(archive_path, 'w', compression=ZIP_DEFLATED) as archive:
        for name in paths:
            archive.write(ROOT / name, name)
        archive.writestr('manifest.json', json.dumps({'files': checksums}, indent=2))
    path = ROOT / 'colab_vision/g3_piloto_rfdetr.ipynb'
    path.write_text(json.dumps(pilot_notebook(), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (output / path.name).write_bytes(path.read_bytes())
    print(archive_path)
    print(path)


if __name__ == '__main__':
    main()
