"""Continúa las trayectorias originales del Drive y compara épocas con calibración."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import torch
import torchvision

from analysis import plan_competicion as comparison
from analysis.entrenar_competicion import write_json
from analysis.evaluate_detector import load_json, sha256
from main import fuse_image_regions, iter_image_regions
from src.dataset import load_split


ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "analysis/trayectoria_original/train.py"
EPOCHS = (5, 8, 12)
ORIGINAL_COMMIT = "96415e7f2d57e9154a119f93fd964caeaa0c1ac1"
BASE_HASH = comparison.code_hash


def historical_attempts(runs, fold):
    if fold == 0:
        root = runs / "g3_experimento_mejoras_completo_v1/fold_0/epocas/fold_0"
    elif fold == 1:
        root = runs / "g3_comparar_epocas_pera_v1/fold_1"
    else:
        return []
    return [root / "entrenamiento", *sorted(root.glob("continuacion_*"))]


def choose_checkpoints(attempts):
    """Exige una trayectoria finalizada y snapshots compatibles, no carpetas vacías."""
    for final in reversed(attempts):
        if not all((final / name).is_file() for name in ("detector.pth", "config.json", "training_history.json")):
            continue
        config = load_json(final / "config.json")
        records = load_json(final / "training_history.json").get("epochs", [])
        if [row["epoch"] for row in records] != list(range(1, 13)):
            continue
        selected = {12: final}
        for epoch in (5, 8):
            for attempt in reversed(attempts):
                candidate = attempt / "checkpoints" / f"epoch_{epoch:03d}"
                if ((candidate / "detector.pth").is_file() and (candidate / "config.json").is_file()
                        and load_json(candidate / "config.json") == config):
                    selected[epoch] = candidate
                    break
        if len(selected) == 3:
            return selected
    return None


def validate_recipe(run, data, splits, fold):
    config = load_json(run / "config.json")
    train_ids, ids, _, checksum = load_split(data, splits, fold)
    comparison.validate_config(config, fold, train_ids, ids, checksum)
    expected = {"epochs": 12, "learning_rate": 0.001, "min_size": 960,
                "small_anchors": True, "batch_size": 1,
                "iscrowd_training": "included_as_positive"}
    if any(config.get(key) != value for key, value in expected.items()) or config.get("mixed_crops"):
        raise ValueError(f"{run}: no pertenece a la receta original de 12 épocas")
    if config.get("experiment") == "competition_v1":
        raise ValueError("La receta nueva no se mezcla con las trayectorias originales")
    return config


def recover(attempts):
    candidates = []
    for attempt in attempts:
        history = attempt / "training_history.json"
        if not history.is_file():
            continue
        records = load_json(history).get("epochs", [])
        paths = [attempt / "detector.pth", *sorted(attempt.glob("checkpoints/epoch_*/detector.pth"))]
        for path in paths:
            if not path.is_file():
                continue
            try:
                saved = torch.load(path, map_location="cpu", weights_only=True)
            except (OSError, EOFError, RuntimeError):
                continue
            epoch = saved.get("epoch", 0)
            if (0 < epoch < 12 and "optimizer_state_dict" in saved
                    and [row["epoch"] for row in records[:epoch]] == list(range(1, epoch + 1))):
                candidates.append((epoch, path, history))
            del saved
    return max(candidates, key=lambda row: row[0]) if candidates else None


def run_visible(command):
    # La salida viaja por stdout de Python, también dentro del cuaderno.
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)


def ensure_trajectory(args, fold):
    old_attempts = historical_attempts(args.runs, fold)
    selected = choose_checkpoints(old_attempts)
    if selected:
        for run in selected.values():
            validate_recipe(run, args.data, args.splits, fold)
        print(f"Fold {fold}: reutilizando checkpoints 5/8/12 del Drive; no se reentrena", flush=True)
        return selected
    if fold in (0, 1):
        raise FileNotFoundError(f"Faltan checkpoints históricos del fold {fold}; no se reiniciará su entrenamiento")
    directory = args.output / "trayectorias" / f"fold_{fold}"
    attempts = sorted(directory.glob("intento_*"))
    selected = choose_checkpoints(attempts)
    if selected:
        for run in selected.values():
            validate_recipe(run, args.data, args.splits, fold)
        return selected
    recovery = recover(attempts)
    destination = directory / f"intento_{len(attempts):03d}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(TRAINER), "--data", str(args.data),
               "--splits", str(args.splits), "--fold", str(fold), "--device", args.device,
               "--output", str(destination), "--epochs", "12", "--learning-rate", "0.001",
               "--min-size", "960", "--small-anchors", "--seed", "42", "--save-resume-state"]
    if recovery:
        epoch, path, history = recovery
        print(f"Fold {fold}: reanudando desde época {epoch} con optimizador", flush=True)
        command.extend(["--resume-from", str(path), "--resume-history", str(history)])
    else:
        epoch = 0
        print(f"Fold {fold}: faltan pesos; entrenando 12 épocas de la receta original", flush=True)
    snapshots = [str(value) for value in (5, 8) if value > epoch]
    if snapshots:
        command.extend(["--keep-epochs", *snapshots])
    run_visible(command)
    selected = choose_checkpoints([*attempts, destination])
    if selected is None:
        raise ValueError(f"Fold {fold}: la trayectoria terminó sin todos sus checkpoints")
    for run in selected.values():
        validate_recipe(run, args.data, args.splits, fold)
    return selected


def progress_predictions(input_dir, output_path, detector, device="cpu", *, image_ids=None, tiling=None):
    predictions = []
    total = len(image_ids)
    started = perf_counter()
    for index, (full, tiled) in enumerate(iter_image_regions(
            input_dir, detector, device, image_ids=image_ids, tiling=tiling), 1):
        predictions.extend(fuse_image_regions(full, tiled, tiling))
        if index == 1 or index % 10 == 0 or index == total:
            elapsed = perf_counter() - started
            remaining = elapsed / index * (total - index)
            print(f"  {output_path.parent.name}: {index}/{total} fotos · "
                  f"{elapsed/60:.1f} min · faltan ~{remaining/60:.1f} min", flush=True)
    write_json(output_path, predictions)


def continuation_hash():
    digest = hashlib.sha256(BASE_HASH().encode())
    for path in [Path(__file__), *sorted(TRAINER.parent.rglob("*.py"))]:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def link_weights(staging, selected, epoch):
    for fold, snapshots in selected.items():
        directory = staging / f"fold_{fold}" / "completo"
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "detector.pth"):
            destination = directory / name
            target = (snapshots[epoch] / name).resolve()
            if destination.is_symlink():
                if destination.resolve() != target:
                    raise ValueError(f"Enlace de checkpoint incompatible: {destination}")
            elif destination.exists():
                raise ValueError(f"Se esperaba un enlace local: {destination}")
            else:
                destination.symlink_to(target)


def select_epochs(reports):
    # La referencia de desarrollo es 5 épocas YA calibradas, no 5 sin calibrar.
    first = reports[0]
    first = {**first, "macro": {"tiles960_calibrado": first["macro"]["tiles960_calibrado"],
                               "tiles960": first["macro"]["tiles960"]}}
    selection = comparison.select_common([first, *reports[1:]])
    best = max(enumerate(reports), key=lambda row: row[1]["macro"]["tiles960_calibrado"]["AP_agnostic"])
    selection["best_common_calibrated_epoch"] = EPOCHS[best[0]]
    selection["epochs_by_report_index"] = list(EPOCHS)
    selection["reference_epoch"] = 5
    selection["best_common_metrics"] = best[1]["macro"]["tiles960_calibrado"]
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "runs", "output", "staging"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    for name in ("data", "splits", "runs", "output", "staging"):
        setattr(args, name, getattr(args, name).resolve())
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Activa GPU T4 antes de continuar")
    configs = []
    for fold in (0, 1):
        selected = choose_checkpoints(historical_attempts(args.runs, fold))
        if not selected:
            raise FileNotFoundError(f"Faltan checkpoints 5/8/12 del fold {fold}")
        config = validate_recipe(selected[12], args.data, args.splits, fold)
        configs.append(config)
        for epoch, run in sorted(selected.items()):
            validate_recipe(run, args.data, args.splits, fold)
            print(f"Reutilizable: fold {fold} · época {epoch} · {run}", flush=True)
    versions = {"torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__)}
    for config in configs:
        if any(config.get(key) != value for key, value in versions.items()):
            raise ValueError(f"Para mantener la receta original se requiere torch {config['torch_version']} "
                             f"y torchvision {config['torchvision_version']}; el runtime tiene {versions}")
    print("Se reutilizan manzana y pera; se entrenan solo los árboles naranja y limón que falten.", flush=True)
    if args.preflight:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {"version": 1, "code_sha256": continuation_hash(), "original_commit": ORIGINAL_COMMIT,
                "annotations_sha256": sha256(args.data / "annotations.json"), "epochs": list(EPOCHS),
                "runtime": versions, "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu"}
    protocol_path = args.output / "protocolo_continuacion.json"
    if protocol_path.exists() and load_json(protocol_path) != protocol:
        raise ValueError("Cambió el código, dataset o runtime; usa otra carpeta de continuación")
    if not protocol_path.exists():
        if any(args.output.iterdir()):
            raise ValueError("La carpeta de continuación debe estar vacía")
        write_json(protocol_path, protocol)
    selected = {fold: ensure_trajectory(args, fold) for fold in range(4)}
    write_json(args.output / "checkpoints_utilizados.json", {
        str(fold): {str(epoch): {"directory": str(run), "checkpoint_sha256": sha256(run / "detector.pth")}
                    for epoch, run in snapshots.items()} for fold, snapshots in selected.items()})
    comparison.write_predictions = progress_predictions
    comparison.code_hash = continuation_hash
    reports = []
    for epoch in EPOCHS:
        print(f"\nCOMPARACIÓN ÉPOCA {epoch}: cuatro árboles, recortes 960 y calibración estricta", flush=True)
        staging = args.staging / f"ep{epoch}"
        link_weights(staging, selected, epoch)
        options = SimpleNamespace(data=args.data, splits=args.splits, weights_root=staging,
                                  layout="fold_{fold}/completo", epoch=epoch, folds=[0, 1, 2, 3],
                                  device=args.device, output=args.output / f"ep{epoch}", rpn_top_n=0,
                                  modes=["tiles960"], calibrate=True, preflight=False)
        comparison.compare(options)
        reports.append(load_json(options.output / "comparacion.json"))
        print(f"ÉPOCA {epoch} terminada · AP calibrado medio "
              f"{reports[-1]['macro']['tiles960_calibrado']['AP_agnostic']:.4f}", flush=True)
    choice = select_epochs(reports)
    write_json(args.output / "seleccion_epocas.json", choice)
    print(f"\nMejor época común por AP calibrado: {choice['best_common_calibrated_epoch']}", flush=True)
    print(f"AP agnóstico medio: {choice['best_common_metrics']['AP_agnostic']:.4f}", flush=True)
    print(f"Criterios completos de promoción: {'sí' if choice['selected'] else 'no'}", flush=True)


if __name__ == "__main__":
    main()
