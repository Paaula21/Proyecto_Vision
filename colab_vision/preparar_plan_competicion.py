"""Empaqueta el código probado y genera el cuaderno de ejecución en Colab."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "main.py", "src/model.py", "src/dataset.py", "src/inference_recortes.py",
    "src/competition_model.py", "src/competition_augmentation.py",
    "splits/make_split.py", "splits/protocols.py", "analysis/evaluate_detector.py", "analysis/validacion_profesor.py",
    "analysis/comparar_fusion.py", "analysis/calibrar_mascaras.py", "Startert Kit/evaluate.py",
    "analysis/entrenar_competicion.py", "analysis/plan_competicion.py",
    "tests/test_plan_competicion.py", "tests/test_calibrar_mascaras.py",
)


def cell(kind, text):
    result = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook():
    cells = [
        cell("markdown", """# g3 · Plan de mejora para la competición

Activa **Entorno de ejecución → Cambiar tipo → GPU T4**. Ejecuta las celdas en orden.
La primera comparación reutiliza los pesos por árbol del Drive, sin reentrenar.
Las salidas nuevas se guardan en `colab_vision/resultados/g3_plan_competicion_v1`.
Una desconexión permite reanudar con el mismo código y runtime. Si estos cambian,
usa un nombre nuevo de salida para conservar la trazabilidad.

Los resultados son validación de desarrollo por árbol y no equivalen al ranking oculto.
"""),
        cell("code", """from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import subprocess, sys, json, zipfile, hashlib, shutil, os
import torch, torchvision
assert torch.cuda.is_available(), 'Activa GPU antes de continuar'
print(torch.cuda.get_device_name(), torch.__version__, torchvision.__version__)
# Se conserva el par torch/torchvision del runtime de Colab.
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pycocotools==2.0.11', 'scipy', 'pillow'], check=True)
"""),
        cell("code", """# Cambia BASE solo si tu carpeta tiene otro nombre.
BASE = Path('/content/drive/MyDrive/colab_vision')
assert BASE.is_dir(), f'No existe {BASE}; corrige BASE'
CODE_ZIP = BASE / 'g3_plan_competicion_codigo_v1.zip'
assert CODE_ZIP.is_file(), f'Falta el paquete de código: {CODE_ZIP}'
WORK = Path('/content/g3_plan_competicion')
WORK.mkdir(exist_ok=True)
with zipfile.ZipFile(CODE_ZIP) as archive:
    archive.extractall(WORK)
manifest = json.loads((WORK / 'manifest.json').read_text())
for name, checksum in manifest['files'].items():
    assert hashlib.sha256((WORK / name).read_bytes()).hexdigest() == checksum, name
os.chdir(WORK)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_plan_competicion.py', '-v'], check=True)
print('Paquete verificado')
"""),
        cell("code", """DATA_ROOT = Path('/content/g3_datos')
DATA_ROOT.mkdir(exist_ok=True)
found = list(DATA_ROOT.rglob('annotations.json'))
if not found:
    with zipfile.ZipFile(BASE / 'fruits_part1.zip') as archive:
        archive.extractall(DATA_ROOT)
found = [path for path in DATA_ROOT.rglob('annotations.json') if (path.parent / 'images').is_dir()]
assert len(found) == 1, f'Se esperaba un único train con imágenes: {found}'
DATA = found[0].parent
assert hashlib.sha256(found[0].read_bytes()).hexdigest() == '1708cfdd5c9e1f59bfec4df780e3660fc7f4913b6e9ab51a2e66d1e99320e67a'
assert len(json.loads(found[0].read_text())['images']) == 200
SPLITS = WORK / 'splits'
subprocess.run([sys.executable, 'splits/make_split.py', '--data', str(DATA), '--out', str(SPLITS)], check=True)
RUNS = BASE / 'resultados'
WEIGHTS = RUNS / 'g3_validacion_profesor_ep5'
OUT = RUNS / 'g3_plan_competicion_v1'
def run(*arguments):
    subprocess.run([sys.executable, '-u', *map(str, arguments)], cwd=WORK, check=True)
COMMON = ['--data', DATA, '--splits', SPLITS, '--device', 'cuda']
"""),
        cell("markdown", """## Primera fase: escala y calibración con los pesos existentes

Primero se comprueban los cuatro checkpoints. Después se evalúan recortes a 800
y 960 y se calibra cada variante con predicciones del mismo detector sobre las
150 fotos de entrenamiento. Las 50 fotos reservadas nunca ajustan el calibrador.
Esta celda puede tardar: incluye inferencia adicional para ajustar la calibración.
Las predicciones verificadas se reutilizan al reanudar.
"""),
        cell("code", """COMPARE = ['-m', 'analysis.plan_competicion', 'compare', *COMMON,
           '--weights-root', WEIGHTS, '--output', OUT / 'escala_calibracion', '--calibrate']
run(*COMPARE, '--preflight')
run(*COMPARE)
from IPython.display import display, Markdown
display(Markdown((OUT / 'escala_calibracion/informe.md').read_text()))
"""),
        cell("markdown", """## Segunda fase: propuestas y trayectorias de entrenamiento

Estas opciones se activan por separado después de revisar la primera fase.
`rpn2000` reutiliza los pesos. Cada receta de entrenamiento parte de COCO y
conserva checkpoints a 5, 8 y 12 épocas para los cuatro árboles.

- `baseline`: receta de referencia del nuevo entrenador.
- `multiscale`: solo cambia la escala de entrenamiento (800/960/1120, lado largo máximo 1600).
- `augmentation`: solo añade volteo y cambios moderados de brillo, contraste y saturación.
- `anchors8`: solo cambia las anclas de 16–256 a 8–128.
- `copy-paste`: añade pegado de una instancia a la augmentation; comparar con `augmentation`.

El donante de copy-paste pertenece al entrenamiento. Se conservan las partes de
la máscara y se resta la oclusión nueva de las instancias que quedan detrás.
No actives todas las recetas a la vez: cada una implica 4 entrenamientos de 12 épocas.
"""),
        cell("code", """RUN_RPN = False
if RUN_RPN:
    run('-m', 'analysis.plan_competicion', 'compare', *COMMON,
        '--weights-root', WEIGHTS, '--output', OUT / 'rpn2000',
        '--modes', 'tiles960', '--calibrate', '--rpn-top-n', 2000)

# Empezar por ['baseline']; comparar el resto una intervención por vez.
TRAIN_RECIPES = []
for recipe in TRAIN_RECIPES:
    assert recipe in ('baseline', 'multiscale', 'augmentation', 'anchors8', 'copy-paste')
    for fold in range(4):
        run('-m', 'analysis.entrenar_competicion', *COMMON, '--fold', fold,
            '--recipe', recipe, '--output', OUT / 'entrenamientos' / recipe / f'fold_{fold}')
    for epoch in (5, 8, 12):
        run('-m', 'analysis.plan_competicion', 'compare', *COMMON,
            '--weights-root', OUT / 'entrenamientos' / recipe,
            '--layout', 'fold_{fold}/checkpoints/epoch_{epoch:03d}', '--epoch', epoch,
            '--output', OUT / f'{recipe}_ep{epoch}', '--modes', 'tiles960', '--calibrate')
"""),
        cell("markdown", """## Selección de una receta común

La referencia es recortes a 800 sin calibración. Solo se consideran informes de
los cuatro árboles y del mismo código. Para proponer una mejora se exige ganar
al menos 0,003 de AP medio, subir AP pequeño, mejorar en 3 de 4 árboles y pasar
la estimación de 20 minutos / 6 GiB. La época se elige para todos los árboles;
no se combina la mejor época de cada árbol. Es selección de desarrollo: el
test oficial independiente y el tiempo del paquete final siguen pendientes.
"""),
        cell("code", """reports = [OUT / 'escala_calibracion/comparacion.json']
reports.extend(sorted(path for path in OUT.glob('*/comparacion.json') if path not in reports))
complete = [path for path in reports if json.loads(path.read_text()).get('complete')]
assert len(complete) == len(reports), 'Hay informes parciales: termina sus cuatro árboles antes de seleccionar'
run('-m', 'analysis.plan_competicion', 'select', '--reports', *reports,
    '--output', OUT / 'seleccion_desarrollo.json')
"""),
    ]
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"colab": {"name": "g3_plan_competicion.ipynb"}, "accelerator": "GPU",
                         "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": cells}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".artifacts/plan_competicion")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checksums = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES}
    destination = args.output / "g3_plan_competicion_codigo_v1.zip"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for name in SOURCES:
            archive.write(ROOT / name, name)
        archive.writestr("manifest.json", json.dumps({"files": checksums}, indent=2))
    path = ROOT / "colab_vision/g3_plan_competicion.ipynb"
    document = notebook()
    for index, content in enumerate(document["cells"]):
        content["id"] = f"competition-{index:02d}"
        if content["cell_type"] == "code" and not content["source"][0].startswith("from google.colab"):
            compile("".join(content["source"]), f"cell-{index}", "exec")
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output / path.name).write_bytes(path.read_bytes())
    print(destination)
    print(path)


if __name__ == "__main__":
    main()
