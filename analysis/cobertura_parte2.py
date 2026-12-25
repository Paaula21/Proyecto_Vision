"""Evalúa las predicciones almacenadas sin volver a cargar el detector."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "fruits_part2/train"
OUT = ROOT / ".artifacts/cobertura_p2"
REPORT = ROOT / "analysis/resultados_parte2"


def read(path):
    return json.loads(path.read_text())


def rle(runs, h, w):
    # De intervalos horizontales [inicio, fin) a RLE de COCO por columnas.
    if not runs:
        return mask.frPyObjects(dict(size=[h,w], counts=[h*w]), h, w)
    a, b = np.array(runs).T
    lengths = b-a
    indices = np.arange(lengths.sum()) + np.repeat(a-lengths.cumsum()+lengths, lengths)
    p = np.sort(indices % w * h + indices // w)
    gaps = np.flatnonzero(np.diff(p)>1)
    bounds = np.column_stack((np.r_[p[0], p[gaps+1]], np.r_[p[gaps], p[-1]]+1))
    counts = np.diff(np.r_[0, bounds.ravel(), h*w]).tolist()
    return mask.frPyObjects(dict(size=[h,w], counts=counts), h, w)


def matches(iou, scores, threshold, minimum):
    valid = np.flatnonzero(scores >= threshold)
    weights = iou[valid].copy()
    weights[weights < minimum] = 0
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return [(valid[i],j) for i,j in zip(rows,cols) if weights[i,j]]


def evaluate(folder, files):
    cams = read(folder/"cameras.json")
    fruits = {f["fruit_id"]:f for f in read(folder/"fruits.json")["fruits"]}
    truth = defaultdict(list)
    for ann in read(folder/"annotations.json")["annotations"]:
        if ann["area"] >= 20:
            truth[ann["image_id"]-1].append(ann)
    hits = defaultdict(Counter)
    n_pred = Counter()
    errors = defaultdict(list)
    times = []
    for frame, path in zip(cams["frames"],files):
        row = read(path)
        n = frame["frame"]
        assert path.stem == f"{folder.name}_{n:03}"
        times.append(dict(seq=folder.name, frame=n, **{k:row[k] for k in ("read","inference","post")}))
        pred = row["detections"]
        gt = truth[n]
        scores = np.array([d["score"] for d in pred])
        rles = [rle(d["runs"], cams["height"], cams["width"]) for d in pred]
        # iscrowd=1 en los datos no debe sustituir la unión por el área predicha.
        iou = np.array(mask.iou(rles,[a["segmentation"] for a in gt],[0]*len(gt))).reshape(len(pred),len(gt))
        pose = np.asarray(frame["camera_to_world"])
        for score in (.05,.3,.7):
            n_pred[score] += int((scores>=score).sum())
            for minimum in (.5,.3):
                counts = hits[score,minimum]
                for i,j in matches(iou,scores,score,minimum):
                    fid = gt[j]["fruit_id"]
                    counts[fid] += 1
                    if (score,minimum) != (.05,.5):
                        continue
                    q = pose[:3,:3].T @ (fruits[fid]["center"]-pose[:3,3])
                    uv = (cams["K"] @ q)[:2]/q[2]
                    box = np.array(pred[i]["box"]).reshape(2,2).mean(axis=0)
                    size = "20-99" if gt[j]["area"]<100 else "100-999" if gt[j]["area"]<1000 else "1000+"
                    errors[size].append([np.linalg.norm(box-uv),np.linalg.norm(pred[i]["center"]-uv)])
    metrics, centers = [], []
    for (score,minimum),counts in hits.items():
        for group,lo,hi in [("all",1,120),("1-2",1,2),("3-10",3,10),(">10",11,120)]:
            v = np.array([counts[k] for k,f in fruits.items() if lo<=f["frames_visible"]<=hi])
            metrics.append(dict(seq=folder.name,score=score,iou=minimum,visible=group,total=len(v),
                                zero=sum(v==0),one=sum(v==1),two=sum(v==2),three_plus=sum(v>=3),
                                pairs=sum(v),predictions=n_pred[score] if group=="all" else ""))
    for size,vals in errors.items():
        (b,m),(bp,mp) = np.percentile(vals,[50,90],axis=0)
        centers.append(dict(seq=folder.name,area=size,n=len(vals),box50=b,mask50=m,box90=bp,mask90=mp))
    return metrics,centers,times


def main():
    tables = [[],[],[]]
    for folder in sorted(DATA.glob("seq_*")):
        files = sorted(OUT.glob(folder.name+"_*.json"))
        assert len(files)==120, folder
        for table, rows in zip(tables,evaluate(folder,files)):
            table.extend(rows)
        print(folder.name, tables[0][-24],flush=True)
    REPORT.mkdir(exist_ok=True)
    for name,rows in zip(("cobertura","centros","tiempos"),tables):
        with (REPORT/(name+".csv")).open("w",newline="",encoding="utf-8") as file:
            writer = csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
