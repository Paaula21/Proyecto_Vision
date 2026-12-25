"""Predicciones reutilizables de la entrega de Parte 1, por fotograma."""
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT / "entrega/team_3"
sys.path.insert(0, str(TEAM))
from main import image_to_tensor, load_detector

DATA = ROOT / "fruits_part2/train"
OUT = ROOT / ".artifacts/cobertura_p2"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def predict(model, path, device):
    start = perf_counter()
    x = image_to_tensor(path).to(device)
    sync(device)
    t = perf_counter()
    result = model([x])[0]
    sync(device)
    end = perf_counter()
    detections = []
    masks = result["masks"][:, 0]
    for i, box in enumerate(result["boxes"].cpu().tolist()):
        # Las máscaras de TorchVision se pegan en la caja con margen.
        mask = (masks[i] >= 0.5).cpu().numpy()
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        if len(rows):
            x0, y0 = int(cols[0]), int(rows[0])
            crop = mask[y0:rows[-1]+1, x0:cols[-1]+1]
            y, u = np.nonzero(crop)
            center = [float(u.mean()+x0), float(y.mean()+y0)]
            pixels = (y+y0)*mask.shape[1]+u+x0
            edges = np.flatnonzero(np.diff(pixels)>1)
            runs = np.column_stack((np.r_[pixels[0], pixels[edges+1]],
                                    np.r_[pixels[edges], pixels[-1]]+1)).tolist()
        else:
            center, runs = None, []
        detections.append(dict(box=box, center=center, runs=runs,
                               label=int(result["labels"][i]), score=float(result["scores"][i])))
    return dict(inference=end-t, read=t-start, post=perf_counter()-end, detections=detections)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.manual_seed(42)
    weights = TEAM / "weights/detector.pth"
    OUT.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    model = load_detector(weights, device)
    sync(device)
    info = dict(load=perf_counter()-t, device=device, torch=torch.__version__,
                sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                threshold=model.roi_heads.score_thresh, threads=torch.get_num_threads())
    print(info, flush=True)
    meta = OUT / "meta.json"
    if meta.exists():
        previous = json.loads(meta.read_text())
        assert all(previous[k] == v for k,v in info.items() if k != "load")
    else:
        meta.write_text(json.dumps(info))
    for seq in sorted(DATA.glob("seq_*")):
        for frame in json.loads((seq/"cameras.json").read_text())["frames"]:
            n = frame["frame"]
            path = OUT / f"{seq.name}_{n:03}.json"
            if path.exists():
                continue
            row = predict(model, seq/"images"/frame["file_name"], device)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(path)
            if n % 10 == 0:
                print(path.stem, row["inference"], len(row["detections"]), flush=True)


if __name__ == "__main__":
    main()
