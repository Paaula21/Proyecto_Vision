"""Mide exposición a máscaras parciales en entrenamiento y cobertura del piloto naranja."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from pycocotools import mask

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis/resultados_parte2"


def save(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def oranges():
    with (OUT/"diagnostico_81.csv").open() as f:
        missed = [r for r in csv.DictReader(f) if r["seq"] == "3"]
    with (OUT/"escalas_imagen.csv").open() as f:
        pilot = [r for r in csv.DictReader(f) if r["seq"] == "seq_03"]
    rows = []
    for r in missed:
        fid = r["fruit_id"]
        row = dict(fruit_id=fid, max_area=r["max_area"], reason=r["reason"], hits=r["hits"])
        for method in ("3x3", "4x4", "5x5", "dirigidos"):
            frames = [p for p in pilot if p["method"] == method]
            assert len(frames) == 6
            row["visible"] = sum(fid in p["ids"].split() for p in frames)
            row[method] = sum(fid in p["seen"].split() for p in frames)
        rows.append(row)
    assert len(rows) == 45
    save("naranjas_piloto.csv", rows)
    for low, high in [(0,100), (100,300), (300,10**9)]:
        subset = [r for r in rows if low <= int(r["max_area"]) < high]
        print(low, len(subset), [sum(r[k] > 0 for r in subset)
              for k in ("visible","3x3","4x4","5x5","dirigidos")], flush=True)


def training():
    raw = json.loads((ROOT/"fruits_part1/train/annotations.json").read_text())
    by_image = defaultdict(list)
    for a in raw["annotations"]:
        if not a["iscrowd"] and a["area"] >= 20:
            by_image[a["image_id"]].append(a)
    rows = []
    scores = []
    stats = []
    for index, image in enumerate(raw["images"]):
        w,h = image["width"],image["height"]
        tw,th = round(.4*w),round(.4*h)
        boxes = [[x,y,tw,th] for y in (0,(h-th)//2,h-th) for x in (0,(w-tw)//2,w-tw)]
        masks = by_image[image["id"]]
        windows = mask.frPyObjects(np.asarray(boxes, float), h,w)
        fraction = mask.iou([a["segmentation"] for a in masks], windows, [1]*9)
        area = np.rint(fraction * np.array([a["area"] for a in masks])[:,None])
        partial = ((fraction < .8) & (area >= 20)).sum(axis=0)
        small = ((area >= 20) & (area < 300)).sum(axis=0)
        full = ((fraction >= .8) & (area >= 20)).sum(axis=0)
        base = index % 9
        # Mantener una de cada dos ventanas originales y favorecer contexto.
        score = partial + small + .25*full
        scores.append(score)
        stats.append((partial, small, full))
        choice = base if index % 2 == 0 or score[base] == score.max() else int(score.argmax())
        for method,k in (("rotacion",base),("parciales",choice)):
            rows.append(dict(image_id=image["id"], method=method, window=k,
                             partial=partial[k], small=small[k], full=full[k]))
    # Asignar las ventanas impares manteniendo exactamente la frecuencia original.
    indices = np.arange(1, len(scores), 2)
    slots = indices % 9
    i,j = linear_sum_assignment(np.array(scores)[indices][:,slots], maximize=True)
    windows = np.arange(len(scores)) % 9
    windows[indices[i]] = slots[j]
    for index, k in enumerate(windows):
        partial, small, full = stats[index]
        rows.append(dict(image_id=raw["images"][index]["id"], method="equilibrada", window=k,
                         partial=partial[k], small=small[k], full=full[k]))
    assert np.array_equal(np.bincount(windows), np.bincount(np.arange(len(scores)) % 9))
    save("recortes_entrenamiento.csv", rows)
    for method in ("rotacion","parciales","equilibrada"):
        print(method, [sum(r[key] for r in rows if r["method"] == method)
                       for key in ("partial","small","full")])


if __name__ == "__main__":
    oranges()
    training()
