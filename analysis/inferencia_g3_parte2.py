"""Ejecuta la entrega RF-DETR sin modificar los datos ni la caché de Mask R-CNN."""
import contextlib
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".artifacts/g3_p2"
TEAM = OUT / "team_g3"
DATA = ROOT / "fruits_part2/train"
SHA = "e3b483efa2b8eb41dad45eb1f58ce522fad4e88923521fe9140ee6e9490b9d96"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    with zipfile.ZipFile(ROOT/"entrega/team_g3.zip") as z:
        for name in z.namelist():
            assert (OUT/name).resolve().is_relative_to(TEAM.resolve())
        z.extractall(OUT)
    sys.path.insert(0,str(TEAM))
    from entrenamiento.datos import dataset_metadata, NAMES
    from src.rfdetr_inference import load_model, predict, uses_grid

    weights = TEAM/"weights"
    path = weights/"detector.pth"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    assert checkpoint["args"]["class_names"]==NAMES and checkpoint["args"]["num_classes"]==4
    first = ROOT/"fruits_part1/train"
    split = dataset_metadata(first)
    counts = Counter(a["category_id"] for a in read(first/"annotations.json")["annotations"]
                     if a["image_id"] in split["train_ids"])
    assert set(counts)=={1,2,3,4}
    cfg = read(weights/"inference.json")
    cal = read(weights/"calibrador.json")
    assert cal["views"]==cfg["views"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.manual_seed(42)
    meta = dict(sha256=SHA, model=checkpoint["model_name"], epoch=checkpoint["epoch"],
                classes=NAMES, annotations=counts, fold=split["fold"], device=device, config=cfg)
    print(meta,flush=True)
    del checkpoint
    start = perf_counter()
    model = load_model(path,cfg["resolution"],device)
    meta["load"] = perf_counter()-start
    cache = OUT/"pred"
    cache.mkdir(exist_ok=True)
    info = cache/"meta.json"
    if info.exists():
        assert read(info)["device"]==device and read(info)["sha256"]==SHA
    else:
        info.write_text(json.dumps(meta))
    for seq in read(DATA/"sequences.json")["sequences"]:
        folder = DATA/seq["folder"]
        for frame in read(folder/"cameras.json")["frames"]:
            n = frame["frame"]
            out = cache/f"{folder.name}_{n:03}.json"
            if out.exists():
                continue
            image = dict(id=n+1,width=seq["width"],height=seq["height"],
                         file_name=str((folder/"images"/frame["file_name"]).resolve()))
            (OUT/"images.json").write_text(json.dumps(dict(images=[image])))
            t = perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                result = predict(model,OUT,OUT/"current.json",device,grid=uses_grid(cfg["views"]),
                                 calibrator=cal,border_weight=cfg["border_weight"],
                                 soft_fusion=cfg["soft_fusion"],consensus=cfg["consensus"])
            elapsed = perf_counter()-t
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(seconds=elapsed,predictions=result)))
            tmp.replace(out)
            if n%10==0:
                print(out.stem,round(elapsed,2),len(result),flush=True)


if __name__=="__main__":
    main()
