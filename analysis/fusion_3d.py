"""Comparación de supresión por distancia y fusión por reproyección."""
import csv
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from triangulacion_parte2 import DATA, OUT, Cameras, error, observations, read, reconstruct, track_2d, vote

CONFIGS = [("radio", mm) for mm in (0, 15, 25, 35, 45, 55, 65, 75, 85, 100)]
CONFIGS += [("conjunta", mm) for mm in (35, 55, 75, 100)]


def evaluate(seq):
    folder = DATA / seq["folder"]
    cam = Cameras(read(folder/"cameras.json"))
    frames = observations(seq, "rf", cam)
    tracks = track_2d(frames, return_indices=True)
    label, _ = vote(frames)
    fruits = read(folder/"fruits.json")["fruits"]
    true = np.array([f["center"] for f in fruits])
    counts = [sum(f["category_id"] == c for f in fruits) for c in range(1,5)]
    for method, mm in CONFIGS:
        xyz, views = reconstruct(cam, frames, tracks, min_views=5, return_support=True,
                                 radius=mm/1000, joint=method=="conjunta")
        for minimum in (5,6):
            centers = xyz[views >= minimum]
            dist = np.linalg.norm(centers[:,None]-true,axis=2)
            i,j = linear_sum_assignment(np.where(dist<=.05,dist,1000.))
            matched = int((dist[i,j]<=.05).sum())
            pred = [len(centers) if k==label else 0 for k in range(1,5)]
            yield dict(seq=seq["id"], method=method, mm=mm, minimum=minimum,
                       count=len(centers), real=len(true), count_error=error(pred,counts),
                       matched=matched, extra=len(centers)-matched, missing=len(true)-matched)


def main():
    rows = []
    for seq in read(DATA/"sequences.json")["sequences"]:
        rows.extend(evaluate(seq))
        print(seq["folder"],flush=True)
    with (OUT/"minimo_vistas.csv").open() as f:
        baseline = {(int(r["seq"]), int(r["minimum"])):r for r in csv.DictReader(f)}
    groups = {}
    for r in rows:
        key = r["method"],r["mm"],r["minimum"]
        groups.setdefault(key,[]).append(r)
        if key[:2]==("radio",35):
            ref = baseline[r["seq"],r["minimum"]]
            assert r["count"]==int(ref["count"]) and r["matched"]==int(ref["matched_5cm"])
    with (OUT/"fusion_3d.csv").open("w",newline="",encoding="utf-8") as file:
        writer = csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key, group in groups.items():
        print(key,[r["count"] for r in group],round(mean(r["count_error"] for r in group)*100,3),
              sum(r["matched"] for r in group))
    for minimum in (5,6,None):
        scores = []
        for sid in range(1,5):
            def objective(key):
                train = [r for r in groups[key] if r["seq"]!=sid]
                return mean(r["count_error"] for r in train),-sum(r["matched"] for r in train)
            best = min((k for k in groups if minimum is None or k[2]==minimum),key=objective)
            test = next(r for r in groups[best] if r["seq"]==sid)
            scores.append(test["count_error"])
            print(sid,best,test["count"])
        print("LOO",minimum,mean(scores))


if __name__=="__main__":
    main()
