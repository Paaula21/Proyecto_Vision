"""Decisión geométrica sobre tramos recuperados tras la fusión al 60 %."""
import csv
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from asociacion_rf import (Association, DATA, OUT, Cameras, error, match, observations,
                           read, reference, vote)


def classify(model, centers, groups, proposal, fraction):
    x,n,med,score,angle,ids = proposal
    distances = np.linalg.norm(centers-x,axis=1)
    nearby = np.flatnonzero(distances<.25)
    compatible = []
    for i in nearby:
        old = groups[i]
        if len(old)<3 or np.intersect1d(model.t[old],model.t[ids]).size:
            continue
        union = np.r_[old,ids]
        y = model.fit(x,union)
        old_ok = np.mean(model.errors(y,old)<1)
        new_ok = np.mean(model.errors(y,ids)<1)
        if old_ok>=fraction and new_ok>=.8:
            compatible.append((old_ok+new_ok,-distances[i],i,y))
    compatible.sort(reverse=True,key=lambda item:item[:2])
    if compatible:
        _,_,i,y = compatible[0]
        for _,_,j,_ in compatible[1:]:
            if np.intersect1d(model.t[groups[i]],model.t[groups[j]]).size:
                continue
            sets = (groups[i],groups[j],ids)
            z = model.fit(y,np.concatenate(sets))
            if all(np.mean(model.errors(z,g)<1)>=fraction for g in sets[:2]) and np.mean(model.errors(z,ids)<1)>=.8:
                return "fusion", [i,j], z
        return "sustitucion", [i], y
    # Si hay un vecino próximo, exigir que aparezcan como objetos distintos.
    for i in np.flatnonzero(distances<.10):
        if len(np.intersect1d(model.t[groups[i]],model.t[ids]))<2:
            return "ambiguo", [], x
    return "nuevo", [], x


def apply(model, centers, groups, recovered, fraction):
    decisions = []
    locked = set()
    for candidate in recovered:
        x,n,med,score,angle,ids = candidate
        action,indices,y = classify(model,centers,groups,candidate,fraction)
        if locked.intersection(indices):
            action,indices = "conflicto",[]
        locked.update(indices)
        decisions.append((action,indices,y,n,med,score,angle))
    return decisions


def variants(centers,decisions):
    for name in ("sustituir","fusionar","amplia","selectiva","alta","multivista"):
        active = np.ones(len(centers),bool)
        points = centers.copy()
        added = []
        counts = Counter()
        for action,indices,y,n,med,score,angle in decisions:
            if action=="sustitucion":
                points[indices[0]] = y
            elif action=="fusion" and name!="sustituir":
                points[indices[0]] = y
                active[indices[1]] = False
            elif action=="nuevo" and (
                name=="amplia" or
                (med<=.5 and angle>=30 and (
                    (name=="selectiva" and score>=.5) or
                    (name=="alta" and score>=.6) or
                    (name=="multivista" and n>=8 and score>=.5)))):
                added.append(y)
            else:
                continue
            counts[action] += 1
        result = np.vstack((points[active],np.array(added).reshape(-1,3)))
        assert len(result)==len(centers)-counts["fusion"]+counts["nuevo"]
        yield name,result,counts


def evaluate(seq):
    frames = observations(seq)
    label,_ = vote(frames)
    cam = Cameras(read(DATA/seq["folder"]/"cameras.json"))
    model = Association(cam,frames,reference(seq["id"]))
    centers,groups = model.merge(.6,return_groups=True)
    methods = [("base",centers,Counter())]
    for suffix,near,fraction in (("60",False,.6),("40",False,.4),("cerca",True,.6)):
        recovered = model.recover(return_ids=True,include_near=near)
        decisions = apply(model,centers,groups,recovered,fraction)
        print(seq["id"],fraction,Counter(d[0] for d in decisions),flush=True)
        methods.extend((f"{name}_{suffix}",p,c) for name,p,c in variants(centers,decisions))
    fruits = read(DATA/seq["folder"]/"fruits.json")["fruits"]
    true = np.array([f["center"] for f in fruits])
    counts = [sum(f["category_id"]==k for f in fruits) for k in range(1,5)]
    original = match(centers,true,.05)
    assert (len(centers),len(original))==[(185,160),(187,166),(179,158),(157,122)][seq["id"]-1]
    for name,points,c in methods:
        current = match(points,true,.05)
        pred = [len(points) if k==label else 0 for k in range(1,5)]
        yield dict(seq=seq["id"],method=name,real=len(true),count=len(points),
                   replaced=c["sustitucion"],merged=c["fusion"],added=c["nuevo"],
                   count_error=error(pred,counts),matched=len(current),
                   gained=len(current.keys()-original.keys()),lost=len(original.keys()-current.keys()),
                   extra=len(points)-len(current),missing=len(true)-len(current))


def main():
    groups = defaultdict(list)
    for seq in read(DATA/"sequences.json")["sequences"]:
        for row in evaluate(seq):
            groups[row["method"]].append(row)
    with (OUT/"sustitucion_rf.csv").open("w",encoding="utf-8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=row,lineterminator="\n")
        writer.writeheader()
        for name,g in groups.items():
            writer.writerows(g)
            print(name,[r["count"] for r in g],round(mean(r["count_error"] for r in g)*100,4),
                  [sum(r[k] for r in g) for k in ("replaced","merged","added","matched","gained","lost","extra","missing")])
    held = []
    for sid in range(1,5):
        def objective(k):
            train = [r for r in groups[k] if r["seq"]!=sid]
            return mean(r["count_error"] for r in train),-sum(r["matched"] for r in train)
        best = min(groups,key=objective)
        test = next(r for r in groups[best] if r["seq"]==sid)
        print(sid,best,test["count"])
        held.append(test["count_error"])
    print("LOO",mean(held))


if __name__=="__main__":
    main()
