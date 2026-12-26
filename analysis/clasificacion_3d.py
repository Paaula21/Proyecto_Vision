"""Clasificación de centros con validación externa e interna por árbol."""
import csv
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from volumen_rf import DATA, OUT, WORK, ORIGIN, STEP, Cameras, prepare, match, read, error

MODELS = {
    "logistica": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "bosque": lambda: RandomForestClassifier(n_estimators=300,min_samples_leaf=5,random_state=42,n_jobs=2),
    "boosting": lambda: GradientBoostingClassifier(n_estimators=100,max_depth=2,
                                                   learning_rate=.05,random_state=42),
}


def load(name):
    with (OUT/name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def candidates(seq):
    sid = seq["id"]
    folder = DATA/seq["folder"]
    cam = Cameras(read(folder/"cameras.json"))
    data = prepare(seq)
    def xyz(rows):
        return np.array([[float(r[k]) for k in "xyz"] for r in rows if int(r["seq"])==sid])
    base = xyz(load("hibrido_xyz.csv"))
    volume = xyz([r for r in load("volumen_xyz.csv") if r["mode"]=="todos"])
    epi = xyz([r for r in load("epipolar_xyz.csv") if int(r["views"])>=7])
    with np.load(WORK.parent/"hibrido_rf"/f"{sid}.npz") as cache:
        previous = cache["a"]
    points = np.vstack((base,volume[cKDTree(base).query(volume)[0]>.05]))
    is_base = np.arange(len(points))<len(base)
    features = {"hybrid":is_base.astype(float),
                "neighbor":cKDTree(points).query(points,k=2)[0][:,1]}
    for name,other in (("volume",volume),("epipolar",epi),("previous",previous)):
        features[name] = np.minimum(.2,cKDTree(other).query(points)[0])
    cell = np.floor((points-ORIGIN)/STEP).astype(int)
    for k in (0,1):
        grid = np.load(WORK/f"{folder.name}_{k}.npy",mmap_mode="r")
        valid = ((cell>=0)&(cell<grid.shape)).all(axis=1)
        values = np.zeros(len(points))
        values[valid] = grid[tuple(cell[valid].T)]
        features[f"map{k}"] = values
    scores = np.zeros((len(points),len(cam.t)))
    errors = np.ones_like(scores)
    for n in range(len(cam.t)):
        ids = np.flatnonzero(data["t"]==n)
        if not len(ids):
            continue
        p,z = cam.project(points,n)
        dist,j = cKDTree(data["uv"][ids]).query(p)
        e = dist/data["tol"][ids[j]]
        good = (z>0)&(e<1)
        scores[good,n] = data["score"][ids[j[good]]]
        errors[good,n] = e[good]
    for cut in (.05,.30):
        valid = scores>=cut
        count = valid.sum(axis=1)
        denom = np.maximum(1,count)
        rays = points[:,None,:]-cam.t
        rays /= np.maximum(1e-12,np.linalg.norm(rays,axis=2,keepdims=True))
        gram = (rays*valid[:,:,None]).transpose(0,2,1)@rays
        features[f"views{cut}"] = count
        features[f"mean{cut}"] = (scores*valid).sum(axis=1)/denom
        features[f"err{cut}"] = (errors*valid).sum(axis=1)/denom
        features[f"quality{cut}"] = (scores*valid*(1-errors**2)).sum(axis=1)
        features[f"angular{cut}"] = (count-np.linalg.eigvalsh(gram)[:,-1])/denom
    features["max_score"] = scores.max(axis=1)
    x = np.column_stack(list(features.values()))
    assert np.isfinite(x).all()
    fruits = read(folder/"fruits.json")["fruits"]
    true = np.array([f["center"] for f in fruits])
    counts = [sum(f["category_id"]==k for f in fruits) for k in range(1,5)]
    labels = np.zeros(len(points),int)
    for idx,_ in match(points,true,.05).values():
        labels[idx] = 1
    print(sid,len(points),labels.sum(),flush=True)
    return dict(x=x,y=labels,points=points,true=true,counts=counts,label=int(data["label"]),base=is_base)


def count_error(tree,keep):
    return error([int(keep.sum()) if c==tree["label"] else 0 for c in range(1,5)],tree["counts"])


def report(sid,tree,method,prob,threshold):
    keep = prob>=threshold
    selected = tree["points"][keep]
    paired = match(selected,tree["true"],.05)
    return dict(seq=sid,method=method,threshold=threshold,candidates=len(prob),positive=int(tree["y"].sum()),
                real=len(tree["true"]),count=len(selected),count_error=count_error(tree,keep),
                matched=len(paired),extra=len(selected)-len(paired),missing=len(tree["true"])-len(paired),
                removed=int((tree["base"]&~keep).sum()),added=int((~tree["base"]&keep).sum()),
                f1=f1_score(tree["y"],keep),ap=average_precision_score(tree["y"],prob))


def main():
    trees = {s["id"]:candidates(s) for s in read(DATA/"sequences.json")["sequences"]}
    rows,details = [],[]
    for sid,t in trees.items():
        row = report(sid,t,"hibrido",t["base"].astype(float),.5)
        assert (row["count"],row["matched"])==[(194,161),(187,175),(194,163),(164,148)][sid-1]
        rows.append(row)
        details.extend(dict(seq=sid,idx=i,x=x,y=y,z=z,hybrid=int(t["base"][i]),positive=t["y"][i])
                       for i,(x,y,z) in enumerate(t["points"]))
    for name,create in MODELS.items():
        # Reutilizar cada entrenamiento sobre dos árboles para las dos validaciones posibles.
        probs = {}
        for size in (2,3):
            for train in combinations(trees,size):
                model = create()
                model.fit(np.vstack([trees[i]["x"] for i in train]),np.hstack([trees[i]["y"] for i in train]))
                for target in trees.keys()-set(train):
                    probs[train,target] = model.predict_proba(trees[target]["x"])[:,1]
        for sid,t in trees.items():
            train = tuple(i for i in trees if i!=sid)
            def objective(cut):
                scores = []
                for val in train:
                    inner = tuple(i for i in train if i!=val)
                    assert sid not in inner and sid!=val
                    scores.append(count_error(trees[val],probs[inner,val]>=cut))
                return np.mean(scores),abs(cut-.5)
            threshold = min([i/100 for i in range(5,96,5)],key=objective)
            p = probs[train,sid]
            for label,cut in (("fijo",.5),("interno",threshold)):
                rows.append(report(sid,t,name+"_"+label,p,cut))
            for r in details:
                if r["seq"]==sid:
                    r[name] = p[r["idx"]]
                    r[name+"_keep"] = int(p[r["idx"]]>=threshold)
    save("clasificacion_3d.csv",rows)
    save("probabilidades_3d.csv",details)
    for key in dict.fromkeys(r["method"] for r in rows):
        g = [r for r in rows if r["method"]==key]
        print(key,[r["count"] for r in g],[r["threshold"] for r in g],
              [round(np.mean([r[k] for r in g]),5) for k in ("count_error","ap","f1")],
              [sum(r[k] for r in g) for k in ("matched","extra","missing","removed","added")])


if __name__=="__main__":
    main()
