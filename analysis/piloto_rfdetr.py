"""Piloto acotado RF-DETR-Seg: dos árboles, máscaras RLE y control de recursos."""

import argparse
import contextlib
from datetime import timedelta
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
import torch

from analysis.calibrar_mascaras import features, fit, quality_targets, rerank
from analysis.entrenar_competicion import write_json
from analysis.evaluate_detector import load_json, load_official_evaluator, sha256
from analysis.validacion_profesor import score_agnostic
from main import coco_rle
from src.dataset import load_split
from src.inference_recortes import encode_tile, suppress_duplicates, tile_windows


ROOT = Path(__file__).resolve().parents[1]
VERSION = "1.13.0"
FOLDS = (1, 2)
NAMES = ["orange", "apple", "pear", "lemon"]
METRICS = ("AP_agnostic", "AP_small_agnostic", "AP50_agnostic", "AP75_agnostic")


def model_options(resolution, device):
    # Conserva la arquitectura y las 100 queries preentrenadas por vista.
    # Las cinco vistas se fusionan hasta 300 detecciones por imagen original.
    return {"resolution": resolution, "device": device, "num_classes": 4,
            "gradient_checkpointing": True, "fused_optimizer": False,
            "model_name": "RFDETRSegSmall"}


def prepare_dataset(data, splits, fold, destination):
    train_ids, val_ids, info, checksum = load_split(data, splits, fold)
    raw = load_json(data / "annotations.json")
    by_id = {image["id"]: image for image in raw["images"]}
    metadata = {"fold": fold, "species": info["val_species"], "train_ids": train_ids,
                "val_ids": val_ids, "annotations_sha256": checksum}
    destination.mkdir(parents=True, exist_ok=True)
    for split, ids in (("train", train_ids), ("valid", val_ids)):
        directory = destination / split
        directory.mkdir(exist_ok=True)
        for image_id in ids:
            image = by_id[image_id]
            name = Path(image["file_name"])
            if name.name != str(name):
                raise ValueError("El nombre de imagen debe ser un nombre local sin directorios")
            source = (data / "images" / name).resolve()
            link = directory / name
            if link.exists() or link.is_symlink():
                if link.resolve() != source:
                    raise ValueError(f"Enlace de datos incompatible: {link}")
            else:
                link.symlink_to(source)
        # RLE y polígonos permanecen intactos: una fruta sigue siendo una instancia.
        dataset = {"images": [by_id[i] for i in ids], "categories": raw["categories"],
                   "annotations": [a for a in raw["annotations"] if a["image_id"] in set(ids)]}
        write_json(directory / "_annotations.coco.json", dataset)
    write_json(destination / "provenance.json", metadata)
    return metadata


def convert_detections(detections, image_id, window, width, height):
    if detections.mask is None:
        if len(detections):
            raise ValueError("El modelo devolvió cajas sin máscaras")
        return []
    left, top, right, bottom = window
    result = []
    for pixels, label, score in zip(detections.mask, detections.class_id, detections.confidence):
        label = int(label)
        if label not in range(4):
            continue  # La clase no-objeto nunca se exporta como fruta.
        pixels = np.asarray(pixels, dtype=bool)
        if pixels.shape != (bottom - top, right - left):
            raise ValueError("Máscara de RF-DETR con dimensiones distintas de su vista")
        if not pixels.any():
            continue
        segmentation = coco_rle(pixels) if window == (0, 0, width, height) else encode_tile(
            pixels, left, top, width, height)
        result.append({"image_id": image_id, "category_id": label + 1,
                       "score": float(score), "segmentation": segmentation})
    return result


@torch.inference_mode()
def predict(model, data, ids, output, device, *, threshold=0.01):
    images = {image["id"]: image for image in load_json(data / "images.json")["images"]}
    predictions = []
    started = perf_counter()
    for index, image_id in enumerate(ids, 1):
        image = images[image_id]
        width, height = image["width"], image["height"]
        with Image.open(data / "images" / image["file_name"]) as source:
            source = source.convert("RGB")
            candidates = []
            windows = [(0, 0, width, height), *dict.fromkeys(tile_windows(width, height))]
            for window in windows:
                autocast = torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else contextlib.nullcontext()
                with autocast:
                    detections = model.predict(source.crop(window), threshold=threshold,
                                               include_source_image=False, antialias=True)
                candidates.extend(convert_detections(detections, image_id, window, width, height))
                del detections
        predictions.extend(suppress_duplicates(candidates, limit=300))
        if index == 1 or index % 10 == 0 or index == len(ids):
            elapsed = perf_counter() - started
            print(f"  {output.parent.name}: {index}/{len(ids)} fotos · {elapsed/60:.1f} min · "
                  f"faltan ~{elapsed/index*(len(ids)-index)/60:.1f} min", flush=True)
    write_json(output, predictions)
    return predictions


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(checkpoint, resolution, device):
    from rfdetr import RFDETR
    return RFDETR.from_checkpoint(str(checkpoint), device=device, resolution=resolution)


def resource_gate(profile, test_images=200):
    estimate = profile["load_seconds"] + test_images * profile["seconds_per_image"]
    peak = profile["peak_cuda_reserved_bytes"]
    # Margen deliberado, no equivalencia de rendimiento T4/RTX 2060.
    return {**profile, "estimated_seconds_for_test": estimate, "test_images": test_images,
            "safety_factor": 2.0, "estimated_seconds_with_margin": 2 * estimate,
            "resource_gate_passed": peak is not None and peak <= 5 * 1024**3 and 2 * estimate <= 1200,
            "limitation": "Medición en esta GPU. No garantiza el tiempo de una RTX 2060; verificar la entrega final."}


def profile_checkpoint(checkpoint, args, ids, output):
    release()
    started = perf_counter()
    model = load_model(checkpoint, args.resolution, args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    loaded = perf_counter() - started
    started = perf_counter()
    predict(model, args.data, ids, output, args.device)
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - started
    profile = resource_gate({"load_seconds": loaded, "images": len(ids),
                             "seconds_per_image": elapsed / len(ids),
                             "inference_seconds_including_json": elapsed,
                             "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()
                             if args.device == "cuda" else None}, args.test_images)
    del model
    release()
    return profile


def build_training(args, metadata, dataset, output, pretrain, *, smoke=False, train_batches=1.0):
    from pytorch_lightning import Callback, seed_everything
    from rfdetr.config import RFDETRSegSmallConfig, SegmentationTrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, RFDETREMACallback, build_trainer

    seed_everything(42, workers=True)
    mc = RFDETRSegSmallConfig(**model_options(args.resolution, args.device), pretrain_weights=str(pretrain))
    tc = SegmentationTrainConfig(
        dataset_dir=str(dataset), output_dir=str(output), epochs=args.epochs,
        batch_size=1, grad_accum_steps=4, eval_batch_size=1, num_workers=0,
        lr=1e-4, lr_encoder=5e-5, warmup_epochs=1, lr_scheduler="cosine",
        lr_scheduler_kwargs={"min_factor": 0.1}, use_ema=True,
        multi_scale=False, expanded_scales=False, scale_jitter=True,
        seed=42, tensorboard=False, wandb=False, progress_bar=None,
        class_names=NAMES, run_test=False, eval_max_dets=300,
        notes={"pilot": "rfdetr_seg_small_v1", **metadata},
    )
    module = RFDETRModelModule(mc, tc, load_encoder_weights=False)
    data_module = RFDETRDataModule(mc, tc)
    ema = RFDETREMACallback(decay=tc.ema_decay, tau=tc.ema_tau)

    class ProgressAndSave(Callback):
        def __init__(self):
            self.completed = []
            self.batches = 0
            self.started = None

        def state_dict(self):
            return {"completed": self.completed}

        def load_state_dict(self, state_dict):
            self.completed = state_dict.get("completed", [])

        def on_train_epoch_start(self, trainer, pl_module):
            self.batches = 0
            self.started = perf_counter()
            print(f"Fold {metadata['fold']} · época {trainer.current_epoch+1}/{args.epochs}", flush=True)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            self.batches += 1
            if self.batches == 1 or self.batches % 25 == 0:
                print(f"  entrenamiento: {self.batches}/{trainer.num_training_batches} lotes", flush=True)

        def on_train_epoch_end(self, trainer, pl_module):
            if self.batches < trainer.num_training_batches:
                print("Presupuesto agotado durante una época; se conservan solo las épocas completas.", flush=True)
                return
            epoch = trainer.current_epoch + 1
            weights = ema.get_ema_model_state_dict()
            if weights is None:
                raise RuntimeError("No se ha generado el estado EMA")
            payload = {"model": {key: value.detach().cpu() for key, value in weights.items()},
                       "args": {**mc.model_dump(mode="json"), **tc.model_dump(mode="json"), "class_names": NAMES},
                       "model_config": mc.model_dump(mode="json"), "model_name": "RFDETRSegSmall", "epoch": epoch}
            snapshot = output / f"epoch_{epoch:03d}.pth"
            temporary = snapshot.with_suffix(".pth.tmp")
            torch.save(payload, temporary)
            temporary.replace(snapshot)
            self.completed.append(epoch)
            write_json(output / "progreso.json", {"complete_epochs": self.completed,
                       "last_epoch_seconds": perf_counter() - self.started})
            print(f"Época {epoch} guardada · {perf_counter()-self.started:.1f} s", flush=True)
            # Un único estado de reanudación en hitos, evitando escribir 500 MB cada época en Drive.
            if epoch in (5, 10, args.epochs) or smoke:
                trainer.save_checkpoint(output / "last.ckpt")
            if epoch not in (5, 10, args.epochs):
                previous = output / f"epoch_{epoch-1:03d}.pth"
                if previous.is_file() and epoch-1 not in (5, 10, args.epochs):
                    previous.unlink()

    progress = ProgressAndSave()
    trainer = build_trainer(
        tc, mc, accelerator="gpu" if args.device == "cuda" else "cpu", devices=1,
        include_training_callbacks=False, extra_callbacks=[ema, progress],
        max_time=timedelta(minutes=args.minutes_per_fold),
        limit_val_batches=0, num_sanity_val_steps=0, logger=False,
        enable_progress_bar=False, enable_checkpointing=False,
        limit_train_batches=1 if smoke else train_batches,
        max_epochs=1 if smoke else args.epochs,
    )
    return trainer, module, data_module, progress


def train_fold(args, metadata, dataset, output, pretrain):
    output.mkdir(parents=True, exist_ok=True)
    completed = output / "entrenamiento_terminado.json"
    if completed.exists():
        return load_json(completed)
    resume = output / "last.ckpt"
    if list(output.glob("epoch_*.pth")) and not resume.exists():
        raise ValueError(f"{output}: no hay estado de optimizador para reanudar; usa otra salida")
    trainer, module, data_module, progress = build_training(args, metadata, dataset, output, pretrain)
    trainer.fit(module, datamodule=data_module, ckpt_path=str(resume) if resume.exists() else None)
    result = {"complete_epochs": progress.completed, "budget_minutes": args.minutes_per_fold,
              "requested_epochs": args.epochs, "budget_limited": len(progress.completed) < args.epochs}
    write_json(completed, result)
    del trainer, module, data_module, progress
    release()
    return result


def evaluate(args, fold, metadata, checkpoint, evaluator, gt, output):
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "resultado.json"
    identity = {"checkpoint_sha256": sha256(checkpoint), "image_ids": metadata["val_ids"],
                "calibration_image_ids": metadata["train_ids"], "resolution": args.resolution}
    if report_path.exists():
        saved = load_json(report_path)
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError("El resultado existente corresponde a otros pesos o imágenes")
        return saved
    print(f"\nFold {fold}: evaluación de 50 fotos y calibración con 150 fotos de entrenamiento", flush=True)
    sample = metadata["val_ids"][::max(1, len(metadata["val_ids"]) // 10)][:10]
    profile = profile_checkpoint(checkpoint, args, sample, output / "muestra.json")
    write_json(output / "perfil.json", profile)
    if not profile["resource_gate_passed"]:
        result = {**identity, "status": "resource_gate_failed", "profile": profile}
        write_json(report_path, result)
        return result
    model = load_model(checkpoint, args.resolution, args.device)
    validation = predict(model, args.data, metadata["val_ids"], output / "validacion.json", args.device)
    adjustment = predict(model, args.data, metadata["train_ids"], output / "ajuste.json", args.device)
    validation, warnings = evaluator.validate(validation, gt)
    adjustment, _ = evaluator.validate(adjustment, gt)
    raw = score_agnostic(evaluator, gt, validation, metadata["val_ids"])
    calibrator = fit(features(adjustment), quality_targets(adjustment, gt))
    candidate = rerank(validation, calibrator)
    calibrated = score_agnostic(evaluator, gt, candidate, metadata["val_ids"])
    write_json(output / "calibrador.json", calibrator)
    write_json(output / "predicciones_calibradas.json", candidate)
    result = {**identity, "status": "evaluated", "raw": raw, "calibrated": calibrated,
              "profile": profile, "warnings": warnings}
    write_json(report_path, result)
    del model
    release()
    return result


def summarize(results, baseline, epoch, requested):
    if set(results) != {str(fold) for fold in FOLDS} or any(row["status"] != "evaluated" for row in results.values()):
        return {"status": "inconclusive_resources", "folds": results, "epoch": epoch}
    reference = {str(fold): baseline["folds"][str(fold)]["variants"]["tiles960_calibrado"]["metrics"] for fold in FOLDS}
    macro = {name: {metric: sum(row[name][metric] for row in results.values()) / 2 for metric in METRICS}
             for name in ("raw", "calibrated")}
    before = {metric: sum(row[metric] for row in reference.values()) / 2 for metric in METRICS}
    delta = {metric: macro["calibrated"][metric] - before[metric] for metric in METRICS}
    wins = sum(results[key]["calibrated"]["AP_agnostic"] > reference[key]["AP_agnostic"] for key in results)
    promising = delta["AP_agnostic"] >= 0.03 and delta["AP_small_agnostic"] > 0 and wins == 2
    return {"status": "promising_pilot" if promising else "no_clear_gain" if epoch == requested else "inconclusive_training_budget",
            "epoch": epoch, "requested_epochs": requested, "folds": results, "baseline": before,
            "candidate": macro, "delta": delta, "trees_improved": wins,
            "limitation": "Solo pera y naranja; no es la media de cuatro árboles ni AP del test oculto."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "baseline", "output", "datasets"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--minutes-per-fold", type=float, default=35)
    parser.add_argument("--test-images", type=int, default=200)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.resolution % 24 or args.epochs < 10 or args.minutes_per_fold <= 0 or args.test_images < 1:
        parser.error("Resolución múltiplo de 24, al menos 10 épocas y presupuestos positivos")
    if args.device != "cuda" or not torch.cuda.is_available():
        parser.error("Este piloto completo necesita GPU CUDA; las pruebas técnicas pueden ejecutarse en CPU")
    if importlib.metadata.version("rfdetr") != VERSION:
        parser.error(f"Instala rfdetr[train]=={VERSION}")
    baseline = load_json(args.baseline)
    if not baseline.get("complete"):
        raise ValueError("La referencia debe contener los cuatro árboles completos")
    metadata = {}
    for fold in FOLDS:
        metadata[fold] = prepare_dataset(args.data, args.splits, fold, args.datasets / f"fold_{fold}")
        original = baseline["protocol"]["folds"][str(fold)]
        if (original["image_ids"] != metadata[fold]["val_ids"]
                or original["annotations_sha256"] != metadata[fold]["annotations_sha256"]):
            raise ValueError("La referencia contiene otras imágenes o anotaciones")
    args.output.mkdir(parents=True, exist_ok=True)
    code_paths = [Path(__file__), ROOT / "analysis/calibrar_mascaras.py", ROOT / "src/inference_recortes.py",
                  ROOT / "Startert Kit/evaluate.py", ROOT / "src/dataset.py"]
    protocol = {"version": 1, "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in code_paths}, "rfdetr": VERSION,
                "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(),
                "resolution": args.resolution, "epochs": args.epochs, "minutes_per_fold": args.minutes_per_fold,
                "baseline_sha256": sha256(args.baseline), "test_images": args.test_images,
                "datasets": metadata}
    # JSON convierte a texto las claves enteras del diccionario de folds.
    protocol = json.loads(json.dumps(protocol))
    path = args.output / "protocolo.json"
    if path.exists() and load_json(path) != protocol:
        raise ValueError("Cambió el protocolo; conserva los resultados y usa otra salida")
    if not path.exists():
        if any(args.output.iterdir()):
            raise ValueError("La salida debe estar vacía")
        write_json(path, protocol)
    from rfdetr import RFDETRSegSmall
    print("Comprobación inicial de tiempo y memoria con cinco vistas por foto", flush=True)
    torch.manual_seed(42)
    initial = RFDETRSegSmall(**model_options(args.resolution, args.device))
    pretrain = Path(initial.model_config.pretrain_weights)
    # Crea un checkpoint completo de la arquitectura adaptada para probar también la carga offline.
    probe = args.output / "comprobacion_inicial.pth"
    torch.save({"model": initial.model.model.state_dict(), "model_config": initial.model_config.model_dump(mode="json"),
                "model_name": "RFDETRSegSmall", "args": {"class_names": NAMES}}, probe)
    del initial
    release()
    sample = metadata[1]["val_ids"][::5][:10]
    profile = profile_checkpoint(probe, args, sample, args.output / "muestra_inicial.json")
    write_json(args.output / "perfil_inicial.json", profile)
    print(json.dumps(profile, indent=2), flush=True)
    if not profile["resource_gate_passed"]:
        write_json(args.output / "conclusion.json", {"status": "initial_resource_gate_failed", "profile": profile})
        print("Piloto detenido antes de entrenar: no pasa el margen de recursos.", flush=True)
        return
    training = {}
    for fold in FOLDS:
        training[fold] = train_fold(args, metadata[fold], args.datasets / f"fold_{fold}",
                                    args.output / f"fold_{fold}/training", pretrain)
    common = set(training[1]["complete_epochs"]) & set(training[2]["complete_epochs"]) & {5, 10, args.epochs}
    if not common:
        write_json(args.output / "conclusion.json", {"status": "inconclusive_training_budget", "training": training})
        return
    epoch = max(common)
    print(f"Comparando la misma época {epoch} en los dos árboles", flush=True)
    evaluator = load_official_evaluator()
    gt = evaluator.load_gt(args.data / "annotations.json")
    results = {}
    for fold in FOLDS:
        checkpoint = args.output / f"fold_{fold}/training/epoch_{epoch:03d}.pth"
        results[str(fold)] = evaluate(args, fold, metadata[fold], checkpoint, evaluator, gt,
                                      args.output / f"fold_{fold}/evaluation_ep{epoch}")
        write_json(args.output / "progreso_evaluacion.json", results)
    report = summarize(results, baseline, epoch, args.epochs)
    write_json(args.output / "conclusion.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "folds"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
