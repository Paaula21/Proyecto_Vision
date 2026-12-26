"""Conteo 3D de árboles monoespecíficos."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def add_count(tasks):
    parser = tasks.add_parser("count", help="Cuenta frutas por secuencia y especie")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--weights-dir", type=Path)
    source.add_argument("--cache-dir", type=Path, help="Reutiliza máscaras RF-DETR por fotograma")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def observations(predictions):
    import cv2
    import numpy as np
    from pycocotools import mask
    from .geometry import SCORE

    frame = []
    for p in predictions:
        if p["score"] < SCORE:
            continue
        seg = p["segmentation"]
        x, y, w, h = map(int, mask.toBbox(seg))
        if not w or not h:
            continue
        crop = mask.decode(seg)[y:y+h, x:x+w]
        contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        (u, v), _ = cv2.minEnclosingCircle(np.concatenate(contours))
        cx, cy = x + u, y + v
        frame.append(dict(box=[cx-w/2, cy-h/2, cx+w/2, cy+h/2],
                          score=p["score"], label=p["category_id"]))
    return frame


def run_count(args):
    from .geometry import Cameras, hybrid

    manifest = read(args.input / "sequences.json")
    rows = []
    with TemporaryDirectory() as tmp:
        if args.cache_dir is None:
            predict = make_predictor(args, Path(tmp))
        for seq in manifest["sequences"]:
            folder = args.input / seq["folder"]
            camera = read(folder / "cameras.json")
            views = camera["frames"]
            views.sort(key=lambda f: f["frame"])
            if len(views) != seq["frames"]:
                raise ValueError(f"Número de cámaras incorrecto en {folder}")
            frames = []
            for view in views:
                index = view["frame"]
                if args.cache_dir is not None:
                    file = args.cache_dir / f"{folder.name}_{index:03d}.json"
                    predictions = read(file)["predictions"]
                else:
                    predictions = predict(folder / "images" / view["file_name"], index + 1)
                frames.append(observations(predictions))
            label, count = hybrid(Cameras(camera), frames)
            print(folder.name, label, count, flush=True)
            for category in manifest["categories"]:
                cid = category["id"]
                rows.append(dict(sequence_id=seq["id"], category_id=cid,
                                 count=count if cid == label else 0))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def make_predictor(args, tmp):
    import os
    from zipfile import ZipFile
    from shutil import copyfileobj

    root = Path(__file__).resolve().parents[2]
    weights = args.weights_dir or root / "weights"
    if args.weights_dir is None and not (weights / "detector.pth").is_file():
        weights = tmp
        with ZipFile(root / "entrega/team_g3.zip") as archive:
            for name in ("detector.pth", "calibrador.json", "inference.json"):
                with archive.open("team_g3/weights/" + name) as src, (tmp / name).open("wb") as dst:
                    copyfileobj(src, dst)

    for name in ("RF_HOME", "HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME"):
        os.environ[name] = str(tmp / name.lower())
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from .detector import build
    return build(weights, args.device, read(weights / "inference.json"), read(weights / "calibrador.json"))
