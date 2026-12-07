"""Genera una continuación autónoma que reutiliza los pesos históricos del Drive."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from preparar_plan_competicion import ROOT, SOURCES, cell, notebook


def continuation_notebook():
    source = notebook()
    intro = cell("markdown", """# g3 · Fase 2: épocas con los pesos del Drive

Este cuaderno continúa el plan después de la selección de la primera fase.
**No ejecutes la fase 2 antigua ni repitas la primera fase.** Activa GPU T4 y
ejecuta todas las celdas de este cuaderno en orden.

1. Reutiliza manzana y pera: sus checkpoints de 5, 8 y 12 épocas ya existen.
2. Entrena únicamente naranja y limón que falten, con la receta original de la PR.
3. Compara 5/8/12 con recortes a 960 y calibración estricta en los cuatro árboles.
4. Elige una época común y contrasta con 5 épocas ya calibradas.

La primera fase queda guardada. Las salidas nuevas van a
`colab_vision/resultados/g3_plan_competicion_v1/fase2_epocas_originales`.
Los mensajes muestran cada 10 fotos el progreso y el tiempo aproximado restante
de la pasada. Cada comparación ajusta el calibrador solo con las 150 fotos de
entrenamiento del mismo detector; las 50 reservadas sirven para evaluar.

Presupuesto orientativo: **3–4 horas en T4**, con variación por Drive y hardware.
Se aprovechan los pesos históricos, pero se recalculan sus predicciones para
medir los tres checkpoints con el mismo código y runtime. No lanza augmentation,
anchors nuevos ni búsqueda de más configuraciones.
""")
    mount = source["cells"][1]
    setup = source["cells"][2]
    setup_text = "".join(setup["source"]).replace("g3_plan_competicion_codigo_v1.zip", "g3_fase2_epocas_codigo_v1.zip")
    setup_text = setup_text.replace("/content/g3_plan_competicion", "/content/g3_fase2_epocas")
    setup_text = setup_text.replace("print('Paquete verificado')", """subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_continuacion_epocas.py', '-v'], check=True)
print('Paquete de continuación verificado', flush=True)""")
    data = cell("code", "".join(source["cells"][3]["source"]).split("def run(*arguments):")[0] + """
PHASE2 = OUT / 'fase2_epocas_originales'
SELECTION = OUT / 'seleccion_desarrollo.json'
assert SELECTION.is_file(), 'Falta la selección de la primera fase'
selection = json.loads(SELECTION.read_text())
print('Primera fase guardada:', selection.get('selected'), flush=True)

# Copia opcional de los pesos iniciales COCO ya presentes en Drive.
initial = BASE / 'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth'
if initial.is_file():
    cache = Path(torch.hub.get_dir()) / 'checkpoints' / initial.name
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.is_file():
        shutil.copyfile(initial, cache)

def run(*arguments):
    # Reenvío explícito a la salida del cuaderno: no deja el subprocess en silencio.
    with subprocess.Popen([sys.executable, '-u', *map(str, arguments)], cwd=WORK,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, arguments)

COMMAND = ['-m', 'analysis.continuacion_epocas', '--data', DATA, '--splits', SPLITS,
           '--runs', RUNS, '--output', PHASE2, '--staging', WORK / 'pesos_enlazados',
           '--device', 'cuda']
""")
    cells = [intro, mount, cell("code", setup_text), data,
        cell("markdown", """## Comprobación previa

Esta celda solo valida los checkpoints históricos, sus particiones y las versiones
de PyTorch/TorchVision. No empieza ningún entrenamiento. Si falla, no continúes:
el mensaje explica el archivo o versión que hay que revisar.
"""),
        cell("code", "run(*COMMAND, '--preflight')\n"),
        cell("markdown", """## Ejecutar la continuación

Esta es la celda larga. Entrena solo lo que falte y guarda checkpoints con estado
del optimizador para reanudar. Después muestra cada 10 imágenes el avance de
validación (50 fotos) y ajuste del calibrador (150 fotos).

El entrenamiento de pera anterior se reanudó sin restaurar su estado aleatorio;
se conserva como trayectoria disponible y no se presenta como una repetición
exacta de una ejecución sin cortes. Se registran las rutas y hashes utilizados.

Si se desconecta Colab, vuelve a ejecutar las celdas en orden con el mismo runtime
y código. Las trayectorias completas y las predicciones verificadas se reutilizan.
"""),
        cell("code", "run(*COMMAND)\n"),
        cell("markdown", """## Resultado y siguiente decisión

Se selecciona una sola época para todos los árboles. La promoción exige mejorar
el AP medio al menos 0,003, subir AP pequeño, ganar en tres árboles y pasar la
estimación de recursos. Elegir con estos datos es desarrollo; el resultado del
test oculto y el perfil del paquete final siguen pendientes.
"""),
        cell("code", """from IPython.display import display, Markdown
for epoch in (5, 8, 12):
    print(f'\\nÉPOCA {epoch}', flush=True)
    display(Markdown((PHASE2 / f'ep{epoch}' / 'informe.md').read_text()))
choice = json.loads((PHASE2 / 'seleccion_epocas.json').read_text())
print('Mejor época común:', choice['best_common_calibrated_epoch'])
print('Métricas:', choice['best_common_metrics'])
print('Cumple los criterios de promoción:', choice['selected'] is not None)
print('Guardado en:', PHASE2)
""")]
    source["cells"] = cells
    source["metadata"]["colab"]["name"] = "g3_fase2_epocas_drive.ipynb"
    for index, content in enumerate(cells):
        content["id"] = f"continuation-{index:02d}"
        if content["cell_type"] == "code":
            compile("".join(content["source"]), f"cell-{index}", "exec")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".artifacts/fase2_epocas")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    vendor = [path.relative_to(ROOT).as_posix() for path in sorted((ROOT / 'analysis/trayectoria_original').rglob('*.py'))]
    paths = [*SOURCES, "analysis/continuacion_epocas.py", "tests/test_continuacion_epocas.py", *vendor]
    checksums = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}
    archive_path = output / "g3_fase2_epocas_codigo_v1.zip"
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for name in paths:
            archive.write(ROOT / name, name)
        archive.writestr("manifest.json", json.dumps({"files": checksums}, indent=2))
    document = continuation_notebook()
    notebook_path = ROOT / "colab_vision/g3_fase2_epocas_drive.ipynb"
    notebook_path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / notebook_path.name).write_bytes(notebook_path.read_bytes())
    print(archive_path)
    print(notebook_path)


if __name__ == "__main__":
    main()
