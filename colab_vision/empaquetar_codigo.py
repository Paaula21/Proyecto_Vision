"""Genera los ZIP de código de los cuadernos a partir de este checkout."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
TRAINER = Path("colab_vision/team_g3_recortes/team_g3")
COMMON = (
    "main.py", "src/model.py", "src/dataset.py", "src/inference_recortes.py",
    "splits/make_split.py", "splits/protocols.py", "analysis/evaluate_detector.py",
    "analysis/validacion_profesor.py", "Startert Kit/evaluate.py",
)
EXPERIMENTS = (*COMMON, "analysis/comparar_fusion.py")
BUNDLES = {
    "validacion_profesor_colab.zip": COMMON,
    "g3_comparar_fusion_codigo.zip": (
        *EXPERIMENTS, "analysis/preparar_entrega_fusion.py", "Startert Kit/check_submission.py",
    ),
    "g3_diagnostico_etapas_codigo.zip": (*EXPERIMENTS, "analysis/diagnosticar_etapas.py"),
    "g3_diagnostico_cajas_gt_codigo.zip": (*EXPERIMENTS, "analysis/diagnosticar_cajas_gt.py"),
    "g3_escala_tta_codigo.zip": (*EXPERIMENTS, "analysis/comparar_inferencia.py"),
    "g3_comparar_epocas_reanudacion_v2.zip": (*EXPERIMENTS, "analysis/comparar_epocas.py"),
    "g3_experimento_mejoras_codigo_v2.zip": (*EXPERIMENTS, "analysis/comparar_epocas.py", "analysis/calibrar_mascaras.py",
        "analysis/experimento_mejoras.py"),
    "g3_calibracion_mascaras_codigo.zip": (*EXPERIMENTS, "analysis/calibrar_mascaras.py"),
    "validacion_externa_colab.zip": (*COMMON, "analysis/validacion_externa.py"),
}


def archive(output, name, files, *, relative_to=ROOT):
    destination = output / name
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(relative_to).as_posix())
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".artifacts/colab_codigo")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    trainer = tuple(path for path in sorted((ROOT / TRAINER).rglob("*"))
                    if path.is_file() and path.suffix in {".md", ".py", ".txt"})
    for name, sources in BUNDLES.items():
        files = [ROOT / source for source in sources]
        if name in ("validacion_profesor_colab.zip", "g3_comparar_fusion_codigo.zip", "g3_comparar_epocas_reanudacion_v2.zip", "g3_experimento_mejoras_codigo_v2.zip"):
            files.extend(trainer)
        archive(output, name, files)
    for name in ("team_g3.zip", "team_g3_recortes.zip"):
        archive(output, name, trainer, relative_to=(ROOT / TRAINER).parent)


if __name__ == "__main__":
    main()
