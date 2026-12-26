"""Consenso entre híbrido y volumen, usando votos fuertes y débiles."""
import csv
from collections import defaultdict
from statistics import mean

import numpy as np
from volumen_rf import OUT, DATA, Cameras, error, match, prepare, read
from hibrido_rf import evidence


def load(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def points(rows):
    return np.array([[float(r[k]) for k in "xyz"] for r in rows])


def main():
    base = load("hibrido_xyz.csv")
    volume = load("volumen_xyz.csv")
    groups = defaultdict(list)
    coords = {}
    for seq in read(DATA/"sequences.json")["sequences"]:
        sid = seq["id"]
        folder = DATA/seq["folder"]
        cam = Cameras(read(folder/"cameras.json"))
        data = prepare(seq)
        a = points([r for r in base if int(r["seq"])==sid])
        variants = {}
        for mode,cut in [("todos",.05),("fuertes",.30)]:
            d = {k:data[k][data["score"]>=cut] for k in ("uv","score","tol","t")}
            b = points([r for r in volume if int(r["seq"])==sid and r["mode"]==mode])
            pairs = match(a,b,.075)
            common = np.array([(a[j]+b[i])/2 for i,(j,_) in pairs.items()])
            union = np.vstack((common,np.delete(a,[j for j,_ in pairs.values()],axis=0),
                               np.delete(b,list(pairs),axis=0)))
            d["times"] = d["t"]
            support,q = evidence(cam,union,d)
            for threshold in (2,2.5,3,3.5,4,4.5,5):
                keep = (np.arange(len(union))<len(common))|((support>=6)&(q>=threshold))
                variants[f"{mode}_{threshold}"] = union[keep]
        true_fruits = read(folder/"fruits.json")["fruits"]
        true = np.array([f["center"] for f in true_fruits])
        counts = [sum(f["category_id"]==k for f in true_fruits) for k in range(1,5)]
        ref = match(a,true,.05)
        for key,xyz in variants.items():
            paired = match(xyz,true,.05)
            pred = [len(xyz) if k==data["label"] else 0 for k in range(1,5)]
            groups[key].append(dict(seq=sid,method=key,count=len(xyz),real=len(true),count_error=error(pred,counts),
                matched=len(paired),extra=len(xyz)-len(paired),missing=len(true)-len(paired),
                gained=len(paired.keys()-ref.keys()),lost=len(ref.keys()-paired.keys())))
            coords[sid,key] = xyz
    def objective(k,sid=None):
        rows = [r for r in groups[k] if r["seq"]!=sid]
        return mean(r["count_error"] for r in rows),-sum(r["matched"] for r in rows)
    best = min(groups,key=objective)
    for k,g in groups.items():
        print(k,[r["count"] for r in g],round(objective(k)[0]*100,3),
              [sum(r[x] for r in g) for x in ("matched","extra","gained","lost")])
    for mode in ("todos","fuertes"):
        scores = []
        for sid in range(1,5):
            k = min((k for k in groups if k.startswith(mode)),key=lambda k:objective(k,sid))
            r = next(r for r in groups[k] if r["seq"]==sid)
            scores.append(r["count_error"])
            print(sid,k,r["count"])
        print(mode,mean(scores))
    table = [dict(seq=s,method=best,x=x,y=y,z=z) for s in range(1,5) for x,y,z in coords[s,best]]
    for name,rows in [("consenso_volumen",[r for group in groups.values() for r in group]),
                      ("consenso_volumen_xyz",table)]:
        with (OUT/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
