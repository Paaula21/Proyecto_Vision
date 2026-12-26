"""Compara cuatro estimadores 2D con fusión conjunta a 100 mm."""
import csv
from collections import defaultdict
from statistics import mean

import cv2
import numpy as np
from pycocotools import mask
from scipy.optimize import linear_sum_assignment

from cobertura_parte2 import matches
from triangulacion_parte2 import (CACHE, DATA, OUT, SCORE, Cameras, error, read,
                                  reconstruct, track_2d, vote)

METHODS = ("caja", "centroide", "circulo", "elipse")


def estimate(seg):
    x,y,w,h = map(int,mask.toBbox(seg))
    crop = mask.decode(seg)[y:y+h,x:x+w]
    rows,cols = np.nonzero(crop)
    centroid = np.array([cols.mean(),rows.mean()])
    contours,_ = cv2.findContours(crop,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    points = np.concatenate(contours)
    circle = cv2.minEnclosingCircle(points)[0]
    ellipse = None
    if len(points)>=5:
        try:
            center,axes,_ = cv2.fitEllipse(points)
            if min(axes)>0 and 0<=center[0]<w and 0<=center[1]<h:
                ellipse = center
        except cv2.error:
            pass
    centers = np.array([[w/2,h/2],centroid,circle,centroid if ellipse is None else ellipse])
    return centers+[x,y], np.array([w,h])/2, ellipse is None


def prepare(seq,cam,fruits):
    folder = DATA/seq["folder"]
    gt = defaultdict(list)
    for a in read(folder/"annotations.json")["annotations"]:
        if a["area"]>=20:
            gt[a["image_id"]-1].append(a)
    xyz = {f["fruit_id"]:f["center"] for f in fruits}
    sets = [[] for _ in METHODS]
    errors = []
    fallback = 0
    for n in range(seq["frames"]):
        preds = [p for p in read(CACHE/f"{folder.name}_{n:03}.json")["predictions"]
                 if p["score"]>=SCORE]
        segs = [p["segmentation"] for p in preds]
        frames = [[] for _ in METHODS]
        centers = []
        for p in preds:
            uv,half,failed = estimate(p["segmentation"])
            fallback += failed
            centers.append(uv)
            for frame,c in zip(frames,uv):
                frame.append(dict(box=np.concatenate((c-half,c+half)),
                                  label=p["category_id"],score=p["score"]))
        for group,frame in zip(sets,frames):
            group.append(frame)
        # Las identidades solo intervienen en el diagnóstico de píxeles.
        anns = gt[n]
        iou = np.asarray(mask.iou(segs,[a["segmentation"] for a in anns],
                                  [0]*len(anns))).reshape(len(preds),len(anns))
        for i,j in matches(iou,np.array([p["score"] for p in preds]),SCORE,.5):
            point = cam.project(xyz[anns[j]["fruit_id"]],n)[0]
            errors.append(np.linalg.norm(centers[i]-point,axis=1))
    return sets,np.array(errors),fallback


def evaluate(seq):
    folder = DATA/seq["folder"]
    cam = Cameras(read(folder/"cameras.json"))
    fruits = read(folder/"fruits.json")["fruits"]
    true = np.array([f["center"] for f in fruits])
    counts = [sum(f["category_id"]==k for f in fruits) for k in range(1,5)]
    sets,errors,fallback = prepare(seq,cam,fruits)
    results = []
    print(folder.name,len(errors),fallback,flush=True)
    for idx,(name,frames) in enumerate(zip(METHODS,sets)):
        tracks = track_2d(frames,return_indices=True)
        label,_ = vote(frames)
        xyz,views = reconstruct(cam,frames,tracks,min_views=5,return_support=True,
                                radius=.100,joint=True)
        for minimum in (5,6):
            centers = xyz[views>=minimum]
            dist = np.linalg.norm(centers[:,None]-true,axis=2)
            i,j = linear_sum_assignment(np.where(dist<=.05,dist,1000.))
            matched = int((dist[i,j]<=.05).sum())
            pred = [len(centers) if k==label else 0 for k in range(1,5)]
            results.append(dict(seq=seq["id"],method=name,minimum=minimum,real=len(true),
                                count=len(centers),count_error=error(pred,counts),
                                matched=matched,extra=len(centers)-matched,missing=len(true)-matched,
                                pairs=len(errors),median_px=np.median(errors[:,idx]),
                                p90_px=np.percentile(errors[:,idx],90),
                                fallback=fallback if name=="elipse" else 0))
    return results,errors


def main():
    rows,all_errors = [],[]
    for seq in read(DATA/"sequences.json")["sequences"]:
        group,errors = evaluate(seq)
        rows.extend(group)
        all_errors.append(errors)
    with (OUT/"fusion_3d.csv").open() as f:
        baseline = {(int(r["seq"]),int(r["minimum"])):r for r in csv.DictReader(f)
                    if r["method"]=="conjunta" and r["mm"]=="100"}
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"],r["minimum"]].append(r)
        if r["method"]=="caja":
            ref = baseline[r["seq"],r["minimum"]]
            assert (r["count"],r["matched"])==(int(ref["count"]),int(ref["matched"]))
    print(np.percentile(np.vstack(all_errors),[50,90],axis=0))
    for k,g in groups.items():
        print(k,[r["count"] for r in g],mean(r["count_error"] for r in g),
              sum(r["matched"] for r in g))
    for m in (5,6,None):
        scores = []
        for sid in range(1,5):
            def objective(k):
                train = [r for r in groups[k] if r["seq"]!=sid]
                return mean(r["count_error"] for r in train),-sum(r["matched"] for r in train)
            best = min((k for k in groups if m is None or k[1]==m),key=objective)
            test = next(r for r in groups[best] if r["seq"]==sid)
            scores.append(test["count_error"])
            print(sid,best,test["count"])
        print("LOO",m,mean(scores))
    with (OUT/"centros_rf.csv").open("w",newline="",encoding="utf-8") as file:
        writer = csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
