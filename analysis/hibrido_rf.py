"""Consenso entre multivista_cerca y reconstrucción epipolar de siete vistas."""
import csv
import json
from collections import defaultdict
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from asociacion_rf import (Association, DATA, OUT, Cameras, error, match, observations,
                           read, reference, vote)
from sustitucion_rf import apply, variants

CACHE = DATA.parents[1]/".artifacts/hibrido_rf"


def prepare(seq):
    sid = seq["id"]
    frames = observations(seq)
    cam = Cameras(read(DATA/seq["folder"]/"cameras.json"))
    model = Association(cam,frames,reference(sid))
    centers,groups = model.merge(.6,return_groups=True)
    recovered = model.recover(return_ids=True,include_near=True)
    decisions = apply(model,centers,groups,recovered,.6)
    a = next(p for name,p,_ in variants(centers,decisions) if name=="multivista")
    with (OUT/"epipolar_xyz.csv").open() as f:
        b = np.array([[float(r[k]) for k in "xyz"] for r in csv.DictReader(f)
                      if int(r["seq"])==sid and int(r["views"])>=7])
    CACHE.mkdir(exist_ok=True,parents=True)
    np.savez(CACHE/f"{sid}.npz",a=a,b=b,label=vote(frames)[0],uv=model.uv,
             times=model.t,tol=model.tol,score=model.score)
    print(sid,len(a),len(b),flush=True)


def evidence(cam,points,data,*,return_frames=False):
    # Repartir todas las observaciones una sola vez entre los candidatos.
    support = np.zeros(len(points),int)
    quality = np.zeros(len(points))
    seen = np.zeros((len(points),len(cam.t)),bool)
    for n in range(len(cam.t)):
        ids = np.flatnonzero(data["times"]==n)
        p,z = cam.project(points,n)
        cost = cdist(p,data["uv"][ids])/data["tol"][ids]
        cost[z<=0] = 2
        i,j = linear_sum_assignment(np.hstack((cost,np.ones((len(points),len(points))))))
        valid = j<len(ids)
        i,j = i[valid],j[valid]
        valid = cost[i,j]<1
        i,j = i[valid],j[valid]
        support[i] += 1
        seen[i,n] = True
        quality[i] += data["score"][ids[j]]*(1-cost[i,j]**2)
    if return_frames:
        return support,quality,seen
    return support,quality


def combine(cam,data):
    a,b = data["a"],data["b"]
    yield "anterior",a
    yield "epipolar",b
    for mm in (50,75,100):
        pairs = match(a,b,mm/1000)
        ib = np.array(list(pairs),dtype=int)
        ia = np.array([pairs[j][0] for j in ib],dtype=int)
        common = (a[ia]+b[ib])/2
        only_a,only_b = np.delete(a,ia,axis=0),np.delete(b,ib,axis=0)
        points = np.vstack((common,only_a,only_b))
        both = np.arange(len(points))<len(common)
        support,q = evidence(cam,points,data)
        yield f"acuerdo_{mm}",common
        yield f"union_{mm}",points
        for minimum in (7,9,11,13):
            yield f"vistas{minimum}_{mm}",points[both|(support>=minimum)]
        for threshold in (3,4,5):
            yield f"calidad{threshold}_{mm}",points[both|((support>=6)&(q>=threshold))]


def evaluate():
    groups = defaultdict(list)
    fruits_table,xyz_table = [],[]
    for seq in read(DATA/"sequences.json")["sequences"]:
        sid = seq["id"]
        folder = DATA/seq["folder"]
        cam = Cameras(read(folder/"cameras.json"))
        with np.load(CACHE/f"{sid}.npz") as f:
            data = dict(f)
        fruits = read(folder/"fruits.json")["fruits"]
        true = np.array([f["center"] for f in fruits])
        counts = [sum(f["category_id"]==k for f in fruits) for k in range(1,5)]
        hits = {}
        for name,points in combine(cam,data):
            paired = match(points,true,.05)
            hits[name] = set(paired)
            pred = [len(points) if k==data["label"] else 0 for k in range(1,5)]
            groups[name].append(dict(seq=sid,method=name,real=len(true),count=len(points),
                count_error=error(pred,counts),matched=len(paired),extra=len(points)-len(paired),
                missing=len(true)-len(paired),gained=len(hits[name]-hits["anterior"]),
                lost=len(hits["anterior"]-hits[name])))
            xyz_table.append((sid,name,points,int(data["label"])))
        a,b = hits["anterior"],hits["epipolar"]
        assert (len(data["a"]),len(a),len(data["b"]),len(b))==[
            (194,161,192,163),(191,168,198,179),(189,161,196,161),(163,129,165,150)][sid-1]
        print(sid,len(a&b),len(a-b),len(b-a),len(a|b),len(true)-len(a|b))
        for j,f in enumerate(fruits):
            fruits_table.append(dict(seq=sid,fruit_id=f["fruit_id"],anterior=int(j in a),
                                     epipolar=int(j in b)))
    def objective(k,excluded=None):
        train = [r for r in groups[k] if r["seq"]!=excluded]
        return mean(r["count_error"] for r in train),-sum(r["matched"] for r in train)
    methods = [k for k in groups if k not in ("anterior","epipolar")]
    best = min(methods,key=objective)
    for k,g in groups.items():
        print(k,[r["count"] for r in g],round(100*objective(k)[0],3),
              [sum(r[x] for r in g) for x in ("matched","extra","missing")])
    held = []
    for sid in range(1,5):
        chosen = min(methods,key=lambda k:objective(k,sid))
        test = next(r for r in groups[chosen] if r["seq"]==sid)
        held.append(test["count_error"])
        print(sid,chosen,test["count"])
    print("LOO",mean(held),"best",best)
    coords = []
    predictions = []
    for sid,k,points,label in xyz_table:
        if k!=best:
            continue
        predictions.extend(dict(sequence_id=sid,category_id=c,count=len(points) if c==label else 0)
                           for c in range(1,5))
        truth = read(DATA/f"seq_{sid:02}"/"fruits.json")["fruits"]
        ids = {truth[j]["fruit_id"] for j in match(points,np.array([f["center"] for f in truth]),.05)}
        for row in fruits_table:
            if row["seq"]==sid:
                row["hibrido"] = int(row["fruit_id"] in ids)
        coords.extend(dict(seq=sid,method=k,category=label,x=x,y=y,z=z) for x,y,z in points)
    (OUT/"conteo_hibrido.json").write_text(json.dumps(predictions,indent=2)+"\n")
    for name,rows in [("hibrido_rf",[r for group in groups.values() for r in group]),
                      ("hibrido_frutas",fruits_table),("hibrido_xyz",coords)]:
        with (OUT/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    for seq in read(DATA/"sequences.json")["sequences"]:
        prepare(seq)
    evaluate()
