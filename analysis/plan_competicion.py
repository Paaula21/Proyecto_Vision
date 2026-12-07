"""Compara escala y calibración estricta, y selecciona una receta común."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
import torchvision

from analysis.calibrar_mascaras import features, fit, quality_targets, rerank
from analysis.entrenar_competicion import write_json
from analysis.evaluate_detector import load_json, load_official_evaluator, sha256
from analysis.validacion_profesor import score_agnostic
from main import load_detector, write_predictions
from src.competition_model import build
from src.dataset import load_split


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("AP_agnostic", "AP_small_agnostic", "AP50_agnostic", "AP75_agnostic")
MODES = {"tiles800": "legacy", "tiles960": "large-tiles"}


def code_hash():
    digest = hashlib.sha256()
    paths = ("analysis/plan_competicion.py", "analysis/calibrar_mascaras.py", "main.py",
             "src/model.py", "src/competition_model.py", "src/inference_recortes.py",
             "analysis/validacion_profesor.py", "Startert Kit/evaluate.py")
    for path in paths:
        digest.update(path.encode())
        digest.update((ROOT / path).read_bytes())
    return digest.hexdigest()


def validate_config(config, fold, train_ids, val_ids, checksum):
    if config.get("fold") != fold or config.get("annotations_sha256") != checksum:
        raise ValueError("El checkpoint pertenece a otro árbol o dataset")
    actual_train, actual_val = config.get("train_ids", []), config.get("val_ids", [])
    if (len(actual_train) != len(set(actual_train)) or len(actual_val) != len(set(actual_val))
            or set(actual_train) != set(train_ids) or set(actual_val) != set(val_ids)
            or set(actual_train) & set(val_ids)):
        raise ValueError("El árbol evaluado debe quedar fuera del entrenamiento y la calibración")
    if config.get("seed") != 42:
        raise ValueError("Se requiere la semilla común 42")


def inputs(args):
    result = {}
    for fold in args.folds:
        train_ids, val_ids, info, checksum = load_split(args.data, args.splits, fold)
        run = args.weights_root / args.layout.format(fold=fold, epoch=args.epoch)
        config = load_json(run / "config.json")
        validate_config(config, fold, train_ids, val_ids, checksum)
        weights = run / "detector.pth"
        if not weights.is_file():
            raise FileNotFoundError(weights)
        result[str(fold)] = {
            "species": info["val_species"], "train_ids": train_ids, "image_ids": val_ids,
            "annotations_sha256": checksum, "checkpoint_sha256": sha256(weights),
            "config": config, "weights": str(weights.resolve()),
        }
    return result


def load_model(item, device, epoch, rpn_top_n):
    state = torch.load(item["weights"], map_location="cpu", weights_only=True)
    if state.get("config") != item["config"] or state.get("epoch") != epoch:
        raise ValueError("Los pesos no corresponden a su configuración o época declarada")
    if item["config"].get("experiment") == "competition_v1":
        model = build(item["config"])
        model.load_state_dict(state["model_state_dict"])
        model = model.to(device).eval()
    else:
        # Reproduce la ruta con la que se midieron los checkpoints históricos.
        del state
        model = load_detector(Path(item["weights"]), device)
    if rpn_top_n:
        model.rpn._pre_nms_top_n["testing"] = max(rpn_top_n, model.rpn._pre_nms_top_n["testing"])
        model.rpn._post_nms_top_n["testing"] = rpn_top_n
    return model


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def predict_cached(args, item, ids, tiling, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path, record_path = directory / "predicciones.json", directory / "perfil.json"
    if record_path.exists():
        record = load_json(record_path)
        if not path.exists() or record["predictions_sha256"] != sha256(path):
            raise ValueError(f"Caché alterada o incompleta: {path}")
        return path, record
    release()
    start = perf_counter()
    model = load_model(item, args.device, args.epoch, args.rpn_top_n)
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    load_seconds = perf_counter() - start
    start = perf_counter()
    temporary = path.with_suffix(".json.tmp")
    write_predictions(args.data, temporary, model, args.device, image_ids=ids, tiling=tiling)
    if args.device == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter() - start
    record = {
        "images": len(ids), "load_seconds": load_seconds,
        "inference_seconds_including_json": seconds, "seconds_per_image": seconds / len(ids),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if args.device == "cuda" else None,
        "predictions_sha256": sha256(temporary),
    }
    temporary.replace(path)
    write_json(record_path, record)
    del model
    release()
    return path, record


def read_predictions(path, ids, evaluator, gt):
    predictions = load_json(path)
    if {prediction["image_id"] for prediction in predictions} - set(ids):
        raise ValueError(f"Predicciones fuera de la partición: {path}")
    return evaluator.validate(predictions, gt)


def resource_profile(profile, extra_seconds=0):
    estimate = profile["load_seconds"] + 200 * (
        profile["seconds_per_image"] + extra_seconds / profile["images"]
    )
    peak = profile["peak_cuda_reserved_bytes"]
    return {**profile, "seconds_reranking": extra_seconds, "estimated_seconds_for_200": estimate,
            "within_estimated_resource_limits": None if peak is None else (
                estimate <= 1200 and peak <= 6 * 1024**3)}


def aggregate(folds, expected_folds=(0, 1, 2, 3)):
    names = list(next(iter(folds.values()))["variants"])
    if any(list(tree["variants"]) != names for tree in folds.values()):
        raise ValueError("Los árboles no contienen las mismas variantes")
    macro = {name: {metric: mean(tree["variants"][name]["metrics"][metric] for tree in folds.values())
                    for metric in METRICS} for name in names}
    return {"complete": set(folds) == {str(fold) for fold in expected_folds},
            "completed_folds": list(folds), "macro": macro, "folds": folds}


def markdown(report):
    lines = ["# Comparación para la competición", "",
             f"Estado: {'completo' if report['complete'] else 'parcial'}; {len(report['folds'])}/4 árboles.", "",
             "Resultados de desarrollo por árbol reservado. No equivalen al AP del test oculto.", "",
             "| Variante | AP agnóstico | AP pequeño | AP50 | AP75 | Tiempo estimado para 200 (s) |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, metrics in report["macro"].items():
        duration = max(tree["variants"][name]["profile"]["estimated_seconds_for_200"]
                       for tree in report["folds"].values())
        values = " | ".join(f"{metrics[key]:.4f}" for key in METRICS)
        lines.append(f"| {name} | {values} | {duration:.1f} |")
    for fold, tree in report["folds"].items():
        lines.extend(["", f"## {tree['species']} (fold {fold})", ""])
        for name, row in tree["variants"].items():
            lines.append(f"- {name}: AP {row['metrics']['AP_agnostic']:.4f}; "
                         f"AP pequeño {row['metrics']['AP_small_agnostic']:.4f}.")
    lines.extend(["", "Calibración: predicciones del mismo detector sobre sus imágenes de entrenamiento; "
                  "el árbol evaluado no participa en el entrenamiento ni en el ajuste del calibrador.",
                  "Los tiempos son estimaciones en esta GPU. Falta medir la entrega final en el hardware del profesor.", ""])
    return "\n".join(lines)


def compare(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA no disponible; activa GPU en Colab")
    items = inputs(args)
    runtime = {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
               "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu"}
    plan = {"version": 1, "code_sha256": code_hash(), "epoch": args.epoch,
            "rpn_top_n": args.rpn_top_n, "calibration": args.calibrate, "modes": args.modes,
            "runtime": runtime, "folds": items}
    if args.preflight:
        print(json.dumps({"status": "ready", "folds": {key: {"species": row["species"],
              "train": len(row["train_ids"]), "validation": len(row["image_ids"])} for key, row in items.items()},
                          "runtime": runtime}, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocolo.json"
    if protocol_path.exists():
        if load_json(protocol_path) != plan:
            raise ValueError("Protocolo, código, runtime o pesos distintos; usa una carpeta de salida nueva")
    else:
        if any(args.output.iterdir()):
            raise ValueError("La carpeta de salida debe estar vacía")
        write_json(protocol_path, plan)
    evaluator = load_official_evaluator()
    gt = evaluator.load_gt(args.data / "annotations.json")
    folds = {}
    for fold, item in items.items():
        row = {"species": item["species"], "variants": {}}
        for mode in args.modes:
            directory = args.output / f"fold_{fold}" / mode
            path, profile = predict_cached(args, item, item["image_ids"], MODES[mode], directory / "validacion")
            predictions, warnings = read_predictions(path, item["image_ids"], evaluator, gt)
            metrics = score_agnostic(evaluator, gt, predictions, item["image_ids"])
            row["variants"][mode] = {"metrics": metrics, "profile": resource_profile(profile), "warnings": warnings}
            if args.calibrate:
                train_path, _ = predict_cached(args, item, item["train_ids"], MODES[mode], directory / "ajuste")
                examples, _ = read_predictions(train_path, item["train_ids"], evaluator, gt)
                model = fit(features(examples), quality_targets(examples, gt))
                start = perf_counter()
                candidate = rerank(predictions, model)
                elapsed = perf_counter() - start
                calibrated_metrics = score_agnostic(evaluator, gt, candidate, item["image_ids"])
                write_json(directory / "calibrador.json", model)
                write_json(directory / "predicciones_calibradas.json", candidate)
                row["variants"][mode + "_calibrado"] = {
                    "metrics": calibrated_metrics, "profile": resource_profile(profile, elapsed),
                    "calibration_image_ids": item["train_ids"], "evaluation_image_ids": item["image_ids"],
                }
            print(f"{item['species']} · {mode}: AP agnóstico {metrics['AP_agnostic']:.4f}", flush=True)
        folds[fold] = row
        report = {"protocol": plan, **aggregate(folds)}
        write_json(args.output / "comparacion.json", report)
        temporary = args.output / "informe.md.tmp"
        temporary.write_text(markdown(report), encoding="utf-8")
        temporary.replace(args.output / "informe.md")


def select_common(reports):
    if not reports or any(not report["complete"] or set(report["folds"]) != {"0", "1", "2", "3"}
                          for report in reports):
        raise ValueError("Se necesitan los cuatro árboles completos en cada comparación")
    reference = reports[0]
    base_name = next(iter(reference["macro"]))
    baseline = reference["macro"][base_name]
    signature = {fold: (item["train_ids"], item["image_ids"], item["annotations_sha256"])
                 for fold, item in reference["protocol"]["folds"].items()}
    candidates = []
    for index, report in enumerate(reports):
        other = {fold: (item["train_ids"], item["image_ids"], item["annotations_sha256"])
                 for fold, item in report["protocol"]["folds"].items()}
        if (other != signature or report["protocol"]["code_sha256"] != reference["protocol"]["code_sha256"]
                or report["protocol"].get("runtime") != reference["protocol"].get("runtime")):
            raise ValueError("Las comparaciones deben usar los mismos IDs, anotaciones, código y runtime")
        for name, metrics in report["macro"].items():
            wins = sum(report["folds"][fold]["variants"][name]["metrics"]["AP_agnostic"] >
                       reference["folds"][fold]["variants"][base_name]["metrics"]["AP_agnostic"]
                       for fold in reference["folds"])
            resources = all(tree["variants"][name]["profile"]["within_estimated_resource_limits"] is True
                            for tree in report["folds"].values())
            candidates.append({"report_index": index, "variant": name, "metrics": metrics,
                               "trees_improved": wins, "resource_estimate_passed": resources,
                               "eligible": resources and wins >= 3
                               and metrics["AP_agnostic"] >= baseline["AP_agnostic"] + 0.003
                               and metrics["AP_small_agnostic"] > baseline["AP_small_agnostic"]})
    eligible = [row for row in candidates if row["eligible"]]
    return {"use": "development_selection_only", "baseline": {"report_index": 0, "variant": base_name},
            "selected": max(eligible, key=lambda row: row["metrics"]["AP_agnostic"]) if eligible else None,
            "candidates": candidates,
            "limitation": "Una receta común, elegida con validación de desarrollo. Requiere test oficial independiente."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    comparison = commands.add_parser("compare")
    for name in ("data", "splits", "weights-root", "output"):
        comparison.add_argument(f"--{name}", type=Path, required=True)
    comparison.add_argument("--layout", default="fold_{fold}/completo")
    comparison.add_argument("--epoch", type=int, default=5)
    comparison.add_argument("--folds", nargs="+", type=int, choices=range(4), default=[0, 1, 2, 3])
    comparison.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    comparison.add_argument("--calibrate", action="store_true")
    comparison.add_argument("--rpn-top-n", type=int, default=0)
    comparison.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    comparison.add_argument("--preflight", action="store_true")
    selection = commands.add_parser("select")
    selection.add_argument("--reports", nargs="+", type=Path, required=True)
    selection.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare":
        if len(set(args.folds)) != len(args.folds) or len(set(args.modes)) != len(args.modes):
            parser.error("No repitas árboles ni variantes")
        if args.epoch < 1 or args.rpn_top_n < 0:
            parser.error("Época positiva y número de propuestas no negativo")
        compare(args)
    else:
        result = select_common([load_json(path) for path in args.reports])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
