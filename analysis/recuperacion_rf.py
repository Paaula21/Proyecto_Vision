"""Recuperación de centros con evidencia débil, sin usar GT para seleccionar."""
import csv
from statistics import mean

import cv2
import numpy as np
from pycocotools import mask
from scipy.optimize import linear_sum_assignment

from triangulacion_parte2 import (CACHE, DATA, OUT, SCORE, Cameras, error, read,
                                  reconstruct, track_2d, vote)
from conteo_parte2 import geometry

CONFIG = {"caja":5, "circulo":6}


def prepare(seq):
    frames = {name:[] for name in CONFIG}
    for n in range(seq["frames"]):
        preds = read(CACHE/f"{seq['folder']}_{n:03}.json")["predictions"]
        for group in frames.values():
            group.append([])
        for p in preds:
            if p["score"] < .05:
                continue
            seg = p["segmentation"]
            x,y,w,h = map(int,mask.toBbox(seg))
            crop = mask.decode(seg)[y:y+h,x:x+w]
            contours,_ = cv2.findContours(crop,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            circle = cv2.minEnclosingCircle(np.concatenate(contours))[0]
            for name,(u,v) in (("caja",(w/2,h/2)),("circulo",circle)):
                cx,cy = x+u,y+v
                frames[name][-1].append(dict(box=[cx-w/2,cy-h/2,cx+w/2,cy+h/2],
                                             score=p["score"],label=p["category_id"]))
    return frames


def build(cam,frames):
    tracks = track_2d(frames,return_indices=True)
    return reconstruct(cam,frames,tracks,joint=True,radius=.100,return_frames=True)


def weak_support(cam,xyz,seen,weak):
    """Una máscara solo puede respaldar un centro y una vista solo cuenta una vez."""
    hits = np.zeros_like(seen)
    for n,frame in enumerate(weak):
        if not frame:
            continue
        uv,diam = geometry(frame)
        p,z = cam.project(xyz,n)
        cost = np.linalg.norm(p[:,None]-uv,axis=2)/np.maximum(3.,.35*diam)
        cost[z<=0] = 2
        # Una máscara explicada por un centro ya observado no recupera otro.
        cost[:,(cost[seen[:,n]]<1).any(axis=0)] = 2
        cost[seen[:,n]] = 2
        i,j = linear_sum_assignment(np.hstack((cost,np.ones((len(xyz),len(xyz))))))
        for a,b in zip(i,j):
            if b<len(frame) and cost[a,b]<1:
                hits[a,n] = True
    assert not (hits & seen).any()
    return hits.sum(axis=1)


def variants(cam,frames,minimum):
    strong = [[d for d in f if d["score"]>=SCORE] for f in frames]
    weak = [[d for d in f if d["score"]<SCORE] for f in frames]
    xyz,seen = build(cam,strong)
    count = seen.sum(axis=1)
    base = count>=minimum
    hits = weak_support(cam,xyz,seen,weak)
    yield "base",xyz[base]
    for name,gap,mult in [("una",1,1),("dos",2,1),("doble",2,2)]:
        deficit = minimum-count
        recover = (~base)&(deficit<=gap)&(hits>=mult*deficit)
        yield name,xyz[base|recover]
    all_xyz,all_seen = build(cam,frames)
    yield "todo",all_xyz[all_seen.sum(axis=1)>=minimum]


def evaluate(seq):
    folder = DATA/seq["folder"]
    cam = Cameras(read(folder/"cameras.json"))
    fruits = read(folder/"fruits.json")["fruits"]
    true = np.array([f["center"] for f in fruits])
    counts = [sum(f["category_id"]==k for f in fruits) for k in range(1,5)]
    for name,frames in prepare(seq).items():
        minimum = CONFIG[name]
        label,_ = vote([[d for d in f if d["score"]>=SCORE] for f in frames])
        for method,centers in variants(cam,frames,minimum):
            dist = np.linalg.norm(centers[:,None]-true,axis=2)
            i,j = linear_sum_assignment(np.where(dist<=.05,dist,1000.))
            matched = int((dist[i,j]<=.05).sum())
            pred = [len(centers) if k==label else 0 for k in range(1,5)]
            yield dict(seq=seq["id"],center=name,minimum=minimum,method=method,
                       real=len(true),count=len(centers),count_error=error(pred,counts),
                       matched=matched,extra=len(centers)-matched,missing=len(true)-matched)


def main():
    with (OUT/"centros_rf.csv").open() as f:
        baseline = {(int(r["seq"]),r["method"]):r for r in csv.DictReader(f)
                    if CONFIG.get(r["method"])==int(r["minimum"])}
    rows = []
    groups = {}
    for seq in read(DATA/"sequences.json")["sequences"]:
        for r in evaluate(seq):
            if r["method"]=="base":
                ref = baseline[r["seq"],r["center"]]
                assert (r["count"],r["matched"])==(int(ref["count"]),int(ref["matched"]))
            rows.append(r)
            groups.setdefault((r["center"],r["method"]),[]).append(r)
        print(seq["folder"],flush=True)
    with (OUT/"recuperacion_rf.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key,g in groups.items():
        print(key,[r["count"] for r in g],round(mean(r["count_error"] for r in g)*100,4),
              [sum(r[k] for r in g) for k in ("matched","extra","missing")])
    for name in (*CONFIG,None):
        held = []
        for sid in range(1,5):
            def objective(key):
                train = [r for r in groups[key] if r["seq"]!=sid]
                return mean(r["count_error"] for r in train),-sum(r["matched"] for r in train)
            best = min((k for k in groups if not name or k[0]==name),key=objective)
            test = next(r for r in groups[best] if r["seq"]==sid)
            print(sid,best,test["count"])
            held.append(test["count_error"])
        print("LOO",name,mean(held))


if __name__=="__main__":
    main()
