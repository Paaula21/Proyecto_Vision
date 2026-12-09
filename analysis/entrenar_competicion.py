"""Trayectorias reanudables con ablaciones independientes y checkpoints 5/8/12."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from src.competition_augmentation import AugmentedFruitDataset
from src.competition_model import build
from src.dataset import FruitDataset, collate_fn, load_split


RECIPES = ("baseline", "multiscale", "augmentation", "anchors8", "copy-paste")
EPOCHS = (5, 8, 12)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def recipe_config(recipe):
    return {
        "normalization": "frozen_bn_coco_v1", "min_size": 960, "small_anchors": True,
        "anchor_min": 8 if recipe == "anchors8" else 16,
        "train_min_sizes": [800, 960, 1120] if recipe == "multiscale" else [960],
        "train_max_size": 1600 if recipe == "multiscale" else 1333,
        "augmentation": recipe in ("augmentation", "copy-paste"),
        "copy_paste": recipe == "copy-paste",
    }


def train(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA no disponible; activa GPU en Colab")
    train_ids, val_ids, info, checksum = load_split(args.data, args.splits, args.fold)
    config = {
        "experiment": "competition_v1", "recipe": args.recipe,
        "architecture": "maskrcnn_resnet50_fpn", "initial_weights": "COCO_V1",
        "categories": {"0": "background", "1": "orange", "2": "apple", "3": "pear", "4": "lemon"},
        "fold": args.fold, "validation_species": info["val_species"],
        "train_ids": train_ids, "val_ids": val_ids, "annotations_sha256": checksum,
        "seed": 42, "epochs": 12, "keep_epochs": list(EPOCHS),
        "learning_rate": 0.001, "batch_size": 1,
        "gradient_clip_norm": 5.0,
        "iscrowd_training": "included_as_positive", **recipe_config(args.recipe),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("La carpeta pertenece a otra receta o partición")
    else:
        if any(args.output.iterdir()):
            raise ValueError("La carpeta de entrenamiento debe estar vacía")
        write_json(config_path, config)

    saved = None
    latest = args.output / "detector.pth"
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Checkpoint incompatible con el protocolo")
    model = build(config, pretrained=saved is None, training=True).to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=0.0005)
    history = []
    if saved is not None:
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history = saved["history"]
        if [entry["epoch"] for entry in history] != list(range(1, saved["epoch"] + 1)):
            raise ValueError("Historial del checkpoint incompleto")
        # Si Colab se cortó entre guardar el último estado y su snapshot, repararlo.
        if saved["epoch"] in EPOCHS:
            snapshot = args.output / "checkpoints" / f"epoch_{saved['epoch']:03d}"
            snapshot.mkdir(parents=True, exist_ok=True)
            write_json(snapshot / "config.json", config)
            if not (snapshot / "detector.pth").exists():
                temporary = snapshot / "detector.pth.tmp"
                torch.save(saved, temporary)
                temporary.replace(snapshot / "detector.pth")
        del saved
    dataset_type = AugmentedFruitDataset if config["augmentation"] else FruitDataset
    options = {"copy_paste": config["copy_paste"]} if config["augmentation"] else {}
    dataset = dataset_type(args.data, train_ids, **options)
    for epoch in range(len(history) + 1, 13):
        # La época reiniciada tras una desconexión vuelve a usar la misma semilla.
        seed = 42 + args.fold * 1000 + epoch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if args.device == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
        loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=0, collate_fn=collate_fn)
        model.train()
        started = perf_counter()
        total = 0.0
        for images, targets in loader:
            images = [image.to(args.device) for image in images]
            targets = [{key: value.to(args.device) for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            loss = sum(model(images, targets).values())
            if not torch.isfinite(loss):
                raise RuntimeError("Pérdida no finita")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item()
        if args.device == "cuda":
            torch.cuda.synchronize()
        history.append({"epoch": epoch, "loss": total / len(loader),
                        "seconds": perf_counter() - started,
                        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if args.device == "cuda" else None})
        state = {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                 "epoch": epoch, "config": config, "history": history,
                 "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__)}
        temporary = latest.with_suffix(".pth.tmp")
        torch.save(state, temporary)
        temporary.replace(latest)
        write_json(args.output / "training_history.json", {"epochs": history})
        if epoch in EPOCHS:
            snapshot = args.output / "checkpoints" / f"epoch_{epoch:03d}"
            snapshot.mkdir(parents=True, exist_ok=True)
            write_json(snapshot / "config.json", config)
            temporary = snapshot / "detector.pth.tmp"
            torch.save(state, temporary)
            temporary.replace(snapshot / "detector.pth")
        print(f"{args.recipe} · fold {args.fold} · época {epoch}/12 · pérdida {history[-1]['loss']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "splits", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(4), required=True)
    parser.add_argument("--recipe", choices=RECIPES, default="baseline")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    # La inicialización también se reproduce entre ejecuciones nuevas.
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    train(args)


if __name__ == "__main__":
    main()
