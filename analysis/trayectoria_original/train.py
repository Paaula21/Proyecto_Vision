"""Entrena el detector con un fold de splits/make_split.py o con todas las imágenes."""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from src.dataset import FruitDataset, collate_fn, load_split, sha256
from src.mixed_crops import MixedCropDataset
from src.model import create_model
from src.runtime_info import hardware_info


def main():
    """
    Leemos los parámetros del comando
        Rutas
        Fold
        Dispositivo
        Numero de épocas
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Carpeta train con images/, images.json y annotations.json")
    parser.add_argument("--splits", type=Path, default=Path("splits"), help="Carpeta con los folds generados")
    split_selection = parser.add_mutually_exclusive_group()
    split_selection.add_argument("--fold", type=int, default=0)
    split_selection.add_argument("--all-data", action="store_true",
                                 help="Entrena con todas las imágenes, sin validación")
    parser.add_argument("--output", type=Path, required=True, help="Directorio nuevo para pesos y configuración")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--keep-epochs", type=int, nargs="+", default=[],
                        help="Guarda pesos, configuración y optimizador en las épocas indicadas")
    parser.add_argument("--resume-from", type=Path, help="Checkpoint anterior con optimizador")
    parser.add_argument("--resume-history", type=Path, help="Historial del checkpoint anterior")
    parser.add_argument("--save-resume-state", action="store_true",
                        help="Conserva el optimizador en el checkpoint de cada época intermedia")
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--min-size", type=int, default=960, help="Lado corto de la imagen dentro del detector")
    parser.add_argument("--small-anchors", action="store_true", help="Usa anclajes de 16 a 256 píxeles para frutas pequeñas")
    parser.add_argument("--exclude-crowd", action="store_true", help="Excluye iscrowd de los objetivos; no ignora esas regiones en la pérdida")
    parser.add_argument("--mixed-crops", action="store_true", help="Alterna fotos completas y recortes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-leaky-split", action="store_true",
                        help="Permite entrenar con el holdout diagnóstico que comparte fruit_id")
    args = parser.parse_args()

    if args.epochs < 1 or args.learning_rate <= 0:
        parser.error("--epochs y --learning-rate deben ser positivos")
    if any(epoch < 1 or epoch > args.epochs for epoch in args.keep_epochs):
        parser.error("--keep-epochs debe contener épocas entre 1 y --epochs")
    if not 1 <= args.min_size <= 1333:
        parser.error("--min-size debe estar entre 1 y 1333")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("Se solicitó CUDA, pero no hay una GPU CUDA disponible")
    if args.output.exists():
        parser.error("--output debe ser un directorio nuevo para no sobrescribir experimentos")
    if bool(args.resume_from) != bool(args.resume_history):
        parser.error("--resume-from requiere --resume-history y viceversa")

    if args.all_data:
        if args.allow_leaky_split:
            parser.error("--allow-leaky-split no tiene sentido con --all-data")
        annotations_path = args.data / "annotations.json"
        annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
        train_ids = sorted(image["id"] for image in annotations["images"])
        input_images = json.loads((args.data / "images.json").read_text(encoding="utf-8"))["images"]
        if (not train_ids or len(train_ids) != len(set(train_ids))
                or len(input_images) != len(train_ids)
                or {image["id"] for image in input_images} != set(train_ids)):
            parser.error("annotations.json e images.json deben contener las mismas imágenes, sin IDs duplicados")
        val_ids = []
        fold_info = {"val_species": None, "protocol": "all_data", "n_shared_fruit_ids": 0}
        annotations_hash = sha256(annotations_path)
    else:
        "Comprobamos el split"
        train_ids, val_ids, fold_info, annotations_hash = load_split(
            args.data, args.splits, args.fold, allow_leaky=args.allow_leaky_split
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    "Preparamos las imágenes de entrenamiento"
    dataset_options = {"exclude_crowd": args.exclude_crowd}
    if args.mixed_crops:
        dataset = MixedCropDataset(args.data, train_ids, seed=args.seed, **dataset_options)
    else:
        dataset = FruitDataset(args.data, train_ids, **dataset_options)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0, collate_fn=collate_fn)
    device = torch.device(args.device)
    # TorchVision selects FrozenBatchNorm and freezes backbone stages when COCO weights are used.
    # Recreate that parameter layout before restoring the saved optimizer.
    model = create_model(
        pretrained=True, min_size=args.min_size, small_anchors=args.small_anchors
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=0.0005)

    config = {
        "architecture": "maskrcnn_resnet50_fpn",
        "initial_weights": "MaskRCNN_ResNet50_FPN_Weights.DEFAULT",
        "categories": {"0": "background", "1": "orange", "2": "apple", "3": "pear", "4": "lemon"},
        "fold": None if args.all_data else args.fold,
        "validation_species": fold_info["val_species"],
        "split_protocol": fold_info["protocol"],
        "split_shared_fruit_ids": fold_info["n_shared_fruit_ids"],
        "train_ids": train_ids,
        "val_ids": val_ids,
        "annotations_sha256": annotations_hash,
        "iscrowd_training": "excluded_from_targets" if args.exclude_crowd else "included_as_positive",
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": 1,
        "min_size": args.min_size,
        "small_anchors": args.small_anchors,
        "seed": args.seed,
        "device": args.device,
        "hardware": hardware_info(args.device, torch),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
    }
    if args.mixed_crops:
        config["mixed_crops"] = {
            "full_fraction": 0.5,
            "crop_width_fraction": 0.55,
            "crop_height_fraction": 544 / 960,
        }
    first_epoch = 1
    history = {"device": args.device, "hardware": config["hardware"], "epochs": []}
    preceding_time = 0
    recovery = None
    if args.resume_from:
        saved = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        epoch = saved["epoch"]
        if not 1 <= epoch < args.epochs or "optimizer_state_dict" not in saved:
            parser.error("El checkpoint debe incluir el optimizador de una época anterior a la final")
        previous_config = saved["config"]
        if any(previous_config.get(key) != value for key, value in config.items()
               if key not in {"hardware", "device", "torch_version", "torchvision_version"}):
            parser.error("La configuración del checkpoint no coincide con esta trayectoria")
        previous = json.loads(args.resume_history.read_text(encoding="utf-8"))["epochs"][:epoch]
        if [entry["epoch"] for entry in previous] != list(range(1, epoch + 1)):
            parser.error("El historial no cubre las épocas del checkpoint")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        restore_rng = "torch_rng_state" in saved and (device.type == "cpu" or "cuda_rng_state" in saved)
        if restore_rng:
            torch.set_rng_state(saved["torch_rng_state"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(saved["cuda_rng_state"], device)
        else:
            torch.manual_seed(args.seed + epoch)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.seed + epoch)
        recovery = {"from_epoch": epoch, "checkpoint_sha256": sha256(args.resume_from),
                    "rng_restored": restore_rng, "fallback_seed": None if restore_rng else args.seed + epoch}
        config = previous_config
        history["epochs"] = previous
        history["recovery"] = recovery
        preceding_time = sum(entry["duration_seconds"] for entry in previous)
        first_epoch = epoch + 1
        del saved
    args.output.mkdir(parents=True)
    serialized_config = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    (args.output / "config.json").write_text(serialized_config, encoding="utf-8")
    if recovery:
        (args.output / "reanudacion.json").write_text(json.dumps(recovery, indent=2) + "\n", encoding="utf-8")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_started = time.perf_counter()
    "Entrena durante el número de épocas indicado"
    for epoch in range(first_epoch, args.epochs + 1):
        if args.mixed_crops:
            dataset.set_epoch(epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_started = time.perf_counter()
        model.train()
        total_loss = 0.0
        component_totals = defaultdict(float)
        for image_number, (images, targets) in enumerate(loader, start=1):
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            losses = model(images, targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"La pérdida no es finita: {losses}")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            for name, component in losses.items():
                component_totals[name] += component.detach().item()
            if image_number % 10 == 0 or image_number == len(loader):
                print(
                    f"Época {epoch}/{args.epochs} | Imagen {image_number}/{len(loader)} | "
                    f"Pérdida media: {total_loss / image_number:.4f}",
                    flush=True,
                )
        "Guarda los resultados"
        checkpoint = {"model_state_dict": model.state_dict(), "epoch": epoch, "config": config}
        resumable = {**checkpoint, "optimizer_state_dict": optimizer.state_dict(),
                     "torch_rng_state": torch.get_rng_state()}
        if device.type == "cuda":
            resumable["cuda_rng_state"] = torch.cuda.get_rng_state(device)
        temporary_weights = args.output / "detector.tmp"
        torch.save(resumable if args.save_resume_state and epoch < args.epochs else checkpoint, temporary_weights)
        temporary_weights.replace(args.output / "detector.pth")
        if epoch in args.keep_epochs:
            snapshot = args.output / "checkpoints" / f"epoch_{epoch:03d}"
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text(serialized_config, encoding="utf-8")
            torch.save(resumable, snapshot / "detector.tmp")
            (snapshot / "detector.tmp").replace(snapshot / "detector.pth")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_finished = time.perf_counter()
        record = {
            "epoch": epoch,
            "batches": len(loader),
            "loss": total_loss / len(loader),
            "loss_components": {name: value / len(loader) for name, value in component_totals.items()},
            "learning_rate": optimizer.param_groups[0]["lr"],
            "duration_seconds": epoch_finished - epoch_started,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        }
        history["epochs"].append(record)
        history["elapsed_seconds"] = preceding_time + epoch_finished - training_started
        history_temp = args.output / "training_history.tmp"
        history_temp.write_text(
            json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        history_temp.replace(args.output / "training_history.json")
        components = " | ".join(f"{name}: {value:.4f}" for name, value in record["loss_components"].items())
        print(f"Época {epoch} | {record['duration_seconds']:.1f} s | {components}", flush=True)
    print(f"Pesos guardados en: {args.output / 'detector.pth'}")


if __name__ == "__main__":
    main()

