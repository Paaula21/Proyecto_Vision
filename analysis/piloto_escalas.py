"""Piloto emparejado de RF-DETR. Una única ejecución por vista compartida."""
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from pycocotools import mask
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"fruits_part2/train"
TEAM = ROOT/".artifacts/g3_p2/team_g3"
OUT = ROOT/".artifacts/piloto_escalas"
SAMPLE = range(0,120,20)
sys.path.insert(0,str(TEAM))
from src.rfdetr_inference import convert_detections, grid_windows, load_model, rerank
from src.rfdetr_soft_fusion import suppress_soft_fragments


def grid(w,h,k):
    width,height = round(1.2*w/k),round(1.2*h/k)
    return [(x,y,x+width,y+height) for y in map(round,np.linspace(0,h-height,k))
            for x in map(round,np.linspace(0,w-width,k))]


def select(preds,windows):
    # Cada máscara vota por la ventana cuyo centro queda más cerca.
    centers = np.array([[(l+r)/2,(t+b)/2] for l,t,r,b in windows])
    votes = np.zeros(len(windows))
    for p in preds:
        if .05<=p["score"]<.30 and mask.area(p["segmentation"])<=400:
            x,y,w,h = mask.toBbox(p["segmentation"])
            j = np.argmin(np.linalg.norm(centers-[x+w/2,y+h/2],axis=1))
            votes[j] += p["score"]
    return np.argsort(-votes,kind="stable")[:4].tolist()


@torch.inference_mode()
def run(model,path,n,calibrator):
    t = perf_counter()
    with Image.open(path) as im:
        image = im.convert("RGB")
    reading = perf_counter()-t
    w,h = image.size
    full = (0,0,w,h)
    grids = {k:grid(w,h,k) for k in (3,4,5)}
    assert grids[3]==list(grid_windows(w,h))
    times,raw = {},{}
    # Rotar el orden de las cuadrículas para repartir la deriva térmica.
    order = [3,4,5]
    start = (n//20)%3
    for win in [full]+[win for k in order[start:]+order[:start] for win in grids[k]]:
        t = perf_counter()
        detections = model.predict(image.crop(win),threshold=.01,include_source_image=False,antialias=True)
        raw[win] = convert_detections(detections,n+1,win,w,h,with_provenance=True)
        del detections
        times[win] = perf_counter()-t
    results = {}
    def fuse(name,windows,overhead=0.):
        t = perf_counter()
        candidates = [p for win in windows for p in raw[win]]
        selected = suppress_soft_fragments(candidates,border_weight=.8,consensus=True)
        preds = rerank(selected,calibrator)
        post = perf_counter()-t
        inference = sum(times[win] for win in windows)
        results[name] = dict(predictions=preds,inference=inference,post=post+overhead,
                             seconds=reading+inference+post+overhead)
        return preds
    base = fuse("3x3",[full]+grids[3])
    t = perf_counter()
    indices = select(base,grids[5])
    overhead = perf_counter()-t+results["3x3"]["post"]
    fuse("dirigidos",[full]+grids[3]+[grids[5][i] for i in indices],overhead)
    results["dirigidos"]["indices"] = indices
    for k in (4,5):
        fuse(f"{k}x{k}",[full]+grids[k])
    return results


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    weights = TEAM/"weights/detector.pth"
    assert hashlib.sha256(weights.read_bytes()).hexdigest()=="e3b483efa2b8eb41dad45eb1f58ce522fad4e88923521fe9140ee6e9490b9d96"
    model = load_model(weights,768,"cpu")
    cal = json.loads((TEAM/"weights/calibrador.json").read_text())
    with torch.inference_mode(),Image.open(DATA/"seq_01/images/frame_001.jpg") as im:
        model.predict(im.convert("RGB"),threshold=.01,include_source_image=False,antialias=True)
    for n in SAMPLE:
        for folder in sorted(DATA.glob("seq_*")):
            path = OUT/f"{folder.name}_{n:03}.json"
            if path.exists():
                continue
            result = run(model,folder/f"images/frame_{n:03}.jpg",n,cal)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(path)
            print(path.stem,[round(r["seconds"],1) for r in result.values()],flush=True)


if __name__=="__main__":
    main()
