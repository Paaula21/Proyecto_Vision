"""Empaqueta y prueba la fusión elegida con el checkpoint de las 200 fotos."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from analysis.comparar_fusion import MODES, write_json
from analysis.evaluate_detector import load_json, sha256


PROJECT = Path(__file__).resolve().parents[1]
TRAIN_CODE = PROJECT / "colab_vision/team_g3_recortes/team_g3"
GPU_LIMIT = 6 * 1024**3

PROFILE = """
import json
import runpy
import socket
import sys
from time import perf_counter

def disable_network(*args, **kwargs):
    raise RuntimeError("La prueba de inferencia bloquea las conexiones de Python")

socket.socket.connect = disable_network
socket.socket.connect_ex = disable_network
socket.socket.sendto = disable_network
socket.getaddrinfo = disable_network

started = perf_counter()
sys.argv = ["main.py", "detect", *sys.argv[1:]]
runpy.run_path("main.py", run_name="__main__")
import torch
cuda = "--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] == "cuda"
if cuda:
    torch.cuda.synchronize()
print(json.dumps({
    "seconds": perf_counter() - started,
    "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None,
    "device": torch.cuda.get_device_name() if cuda else "cpu",
}))
"""


def install_submission_files(package, weights, mode, report):
    (package / "weights").mkdir(parents=True)
    (package / "src").mkdir()
    shutil.copyfile(PROJECT / "main.py", package / "main.py")
    shutil.copyfile(TRAIN_CODE / "requirements.txt", package / "requirements.txt")
    for filename in ("model.py", "inference_recortes.py"):
        shutil.copyfile(PROJECT / "src" / filename, package / "src" / filename)
    shutil.copyfile(weights, package / "weights/detector.pth")
    shutil.copyfile(weights.with_name("config.json"), package / "weights/config.json")
    write_json(package / "weights/inference.json", {"tiling": mode})
    shutil.copytree(
        TRAIN_CODE, package / "entrenamiento",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    lines = [
        "# g3 · Mask R-CNN",
        "",
        f"Inferencia con imagen completa y cuatro recortes. Fusión seleccionada: `{mode}`.",
        "El modelo final se entrenó con las 200 fotos completas y pesos iniciales COCO.",
        "",
        "Reproducción del entrenamiento desde esta carpeta:",
        "",
        "```bash",
        "python entrenamiento/train.py --data /ruta/fruits_part1/train --all-data --device cuda --epochs 5 --learning-rate 0.001 --min-size 960 --small-anchors --seed 42 --output /ruta/entrenamiento_g3",
        "```",
        "",
        "Validación dejando un árbol fuera. AP agnóstico medio:",
        "",
        *(f"- `{name}` · {report['macro'][name]['AP_agnostic']:.4f}" for name in MODES),
    ]
    (package / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_submission(package, work, data, device, count):
    kit = PROJECT / "Startert Kit"
    sys.path.insert(0, str(kit))
    spec = importlib.util.spec_from_file_location("official_submission_check", kit / "check_submission.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    errors, warnings, size = checker.check_folder(package)
    if errors:
        raise ValueError("; ".join(errors))
    sample = work / "input"
    ids = checker.make_input(data, sample, count)
    predictions = work / "predictions.json"
    run = subprocess.run(
        [sys.executable, "-B", "-c", PROFILE, "--input", str(sample), "--output",
         str(predictions), "--device", device],
        cwd=package, capture_output=True, text=True, timeout=checker.TIME_LIMIT_S,
    )
    if run.returncode:
        raise RuntimeError(run.stdout + run.stderr)
    profile = json.loads(run.stdout.strip().splitlines()[-1])
    _, error, score_warnings = checker.score(data / "annotations.json", predictions, ids)
    if error:
        raise ValueError(error)
    estimate = profile["seconds"] * checker.TEST_IMAGES / len(ids)
    peak = profile["peak_cuda_reserved_bytes"]
    return {
        **profile, "images": len(ids), "size_mb": size,
        "estimated_seconds_for_200": estimate,
        "within_projected_gpu_limits": (
            estimate <= checker.TIME_LIMIT_S and peak <= GPU_LIMIT if peak is not None else None
        ),
        "warnings": warnings + list(score_warnings),
    }


def package_submission(report_path, data, weights, output, device, count):
    report = load_json(report_path)
    mode = report["selected_tiling"]
    annotation_hash = sha256(data / "annotations.json")
    if mode not in MODES or set(report["folds"]) != {"0", "1", "2", "3"}:
        raise ValueError("Se necesita el informe completo de la comparación de fusiones")
    if report["annotations_sha256"] != annotation_hash:
        raise ValueError("El informe corresponde a otras anotaciones")
    config = load_json(weights.with_name("config.json"))
    ids = {image["id"] for image in load_json(data / "images.json")["images"]}
    if (len(ids) != 200 or set(config["train_ids"]) != ids or config["val_ids"]
            or config["annotations_sha256"] != annotation_hash or config.get("mixed_crops")
            or config["min_size"] != 960 or config["small_anchors"] is not True
            or config["epochs"] != 5):
        raise ValueError("Se necesita el checkpoint de cinco épocas entrenado con las 200 fotos completas")
    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / "team_g3.zip"
    if archive_path.exists():
        raise FileExistsError(archive_path)
    with tempfile.TemporaryDirectory(prefix=".entrega-", dir=output) as temp:
        work = Path(temp)
        team = work / "team_g3"
        install_submission_files(team, weights, mode, report)
        profile = verify_submission(team, work, data, device, count)
        write_json(output / "comprobacion_entrega.json", {"tiling": mode, **profile})
        if profile["within_projected_gpu_limits"] is False:
            raise ValueError("La prueba supera la estimación de tiempo o el límite de memoria del profesor")
        temporary_archive = work / "team_g3.zip"
        with ZipFile(temporary_archive, "w", compression=ZIP_DEFLATED) as archive:
            for path in sorted(team.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(work).as_posix())
        temporary_archive.replace(archive_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--images", type=int, default=10)
    args = parser.parse_args()
    if args.images < 1:
        parser.error("--images debe ser positivo")
    package_submission(args.report, args.data, args.weights, args.output, args.device, args.images)


if __name__ == "__main__":
    main()
