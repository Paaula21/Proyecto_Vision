"""Verifica nuevas máscaras en la posición prevista antes de aceptar un centro."""
import csv
from collections import defaultdict
from statistics import mean

import numpy as np
from pycocotools import mask

from centros_rf import estimate
from hibrido_rf import DATA, OUT, CACHE, Cameras, combine, evidence, match, read, error

WORK = DATA.parents[1]/".artifacts/recortes_3d"


def confirmations(tasks):
    by_frame = defaultdict(list)
    seconds = defaultdict(float)
    for i,t in enumerate(tasks):
        result = read(WORK/f"{i:04}.json")
        seconds[t["seq"]] += result["seconds"]
        for p in result["predictions"]:
            if p["category_id"]!=t["label"] or p["score"]<.30:
                continue
            centers,half,_ = estimate(p["segmentation"])
            residual = np.linalg.norm(centers[2]-t["uv"])/max(3.,.7*np.sqrt(half.prod()))
            if residual<1:
                by_frame[t["seq"],t["frame"]].append((p["score"]*(1-residual**2),t["k"],p["segmentation"]))
    result = defaultdict(list)
    for (sid,f),options in by_frame.items():
        used,accepted = set(),[]
        for value,k,seg in sorted(options,key=lambda x:-x[0]):
            if k in used or (accepted and mask.iou([seg],accepted,[0]*len(accepted)).max()>=.5):
                continue
            used.add(k)
            accepted.append(seg)
            result[sid,k].append((f,value))
    return result,seconds


def evaluate(seq,tasks,hits):
    sid = seq["id"]
    cam = Cameras(read(DATA/seq["folder"]/"cameras.json"))
    with np.load(CACHE/f"{sid}.npz") as f:
        data = dict(f)
    methods = dict(combine(cam,data))
    points = methods["union_100"]
    n,q,seen = evidence(cam,points,data,return_frames=True)
    keep = (np.arange(len(points))<len(methods["acuerdo_100"]))|((n>=6)&(q>=3))
    plans = defaultdict(list)
    for t in tasks:
        if t["seq"]==sid:
            k = t["k"]
            assert not keep[k] and not seen[k,t["frame"]]
            assert np.allclose(cam.project(points[k],t["frame"])[0],t["uv"])
            plans[k].append(t["frame"])
    added = np.zeros(len(n),int)
    quality = np.zeros(len(n))
    details = []
    for k in np.flatnonzero(~keep):
        found = hits[sid,k]
        added[k] = len(found)
        quality[k] = sum(v for _,v in found)
        details.append(dict(seq=sid,k=k,views=n[k],quality=q[k],crops=len(plans[k]),
                            hits=added[k],gain=quality[k],frames=" ".join(map(str,plans[k])),
                            confirmed=" ".join(str(f) for f,v in found)))
    valid = (~keep)&(n+added>=6)&(q+quality>=3)
    rules = {"base":keep,"vistas":keep|(valid&(n<6)),"calidad":keep|(valid&(n>=6)),
             "ambos":keep|valid,"doble":keep|(valid&(added>=2)),
             "triple":keep|(valid&(added>=3))}
    fruits = read(DATA/seq["folder"]/"fruits.json")["fruits"]
    true = np.array([f["center"] for f in fruits])
    counts = [sum(f["category_id"]==k for f in fruits) for k in range(1,5)]
    original = match(points[keep],true,.05)
    assert (keep.sum(),len(original))==[(194,161),(187,175),(194,163),(164,148)][sid-1]
    rows = []
    for name,accept in rules.items():
        selected = points[accept]
        current = match(selected,true,.05)
        gained = current.keys()-original.keys()
        pred = [len(selected) if c==data["label"] else 0 for c in range(1,5)]
        rows.append(dict(seq=sid,method=name,real=len(true),count=len(selected),
                         count_error=error(pred,counts),matched=len(current),
                         extra=len(selected)-len(current),missing=len(true)-len(current),
                         gained=len(gained),lost=len(original.keys()-current.keys()),
                         gained_ids=" ".join(str(fruits[j]["fruit_id"]) for j in sorted(gained))))
    return rows,details


def main():
    tasks = read(WORK/"plan.json")
    hits,seconds = confirmations(tasks)
    rows,details = [],[]
    for seq in read(DATA/"sequences.json")["sequences"]:
        group,info = evaluate(seq,tasks,hits)
        rows.extend(group)
        details.extend(info)
        print(seq["id"],seconds[seq["id"]],sum(r["crops"] for r in info),sum(r["hits"] for r in info))
    assert len(details)==76
    for name,table in [("recortes_3d",rows),("candidatos_3d",details)]:
        with (OUT/(name+".csv")).open("w",encoding="utf-8",newline="") as file:
            writer = csv.DictWriter(file,fieldnames=table[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    for method in dict.fromkeys(r["method"] for r in rows):
        g = [r for r in rows if r["method"]==method]
        print(method,[r["count"] for r in g],mean(r["count_error"] for r in g)*100,
              [sum(r[k] for r in g) for k in ("matched","extra","missing","gained","lost")])


if __name__=="__main__":
    main()
