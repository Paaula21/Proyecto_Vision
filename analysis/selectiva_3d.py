"""Decisión selectiva con consenso geométrico inmutable y CV anidada."""
from itertools import combinations, product

import numpy as np

from clasificacion_3d import (DATA, MODELS, candidates, count_error, match, read, save)
from hibrido_rf import CACHE

METHODS = ("bosque", "boosting", "acuerdo")
FIXED = (.15, .75)
CUTS = list(product((.05,.10,.15,.20,.25,.30),(.50,.60,.70,.75,.80,.90,.95)))


def prepare(seq):
    t = candidates(seq)
    with np.load(CACHE/f"{seq['id']}.npz") as data:
        a,b = data["a"],data["b"]
    # Mismo emparejamiento uno a uno del híbrido calidad3_100.
    common = np.array([(a[i]+b[j])/2 for j,(i,_) in match(a,b,.10).items()])
    np.testing.assert_allclose(t["points"][:len(common)],common,atol=1e-10,rtol=0)
    t["protected"] = np.arange(len(t["x"]))<len(common)
    assert np.all(t["base"][t["protected"]])
    return t


def train_models(trees,only_ambiguous):
    predictions = {}
    for size in (2,3):
        for train in combinations(trees,size):
            masks = {i:~trees[i]["protected"] if only_ambiguous else slice(None) for i in train}
            x = np.vstack([trees[i]["x"][masks[i]] for i in train])
            y = np.hstack([trees[i]["y"][masks[i]] for i in train])
            for name in METHODS[:2]:
                model = MODELS[name]()
                model.fit(x,y)
                for target in trees.keys()-set(train):
                    tree = trees[target]
                    ambiguous = ~tree["protected"]
                    p = np.full(len(ambiguous),np.nan)
                    p[ambiguous] = model.predict_proba(tree["x"][ambiguous])[:,1]
                    predictions[train,target,name] = p
    return predictions


def decide(tree,probs,train,target,method,cuts):
    assert target not in train
    low,high = cuts
    models = METHODS[:2] if method=="acuerdo" else (method,)
    scores = np.vstack([probs[train,target,m] for m in models])
    keep = tree["base"].copy()
    keep[~tree["protected"] & (scores<low).all(axis=0)] = False
    keep[(~tree["base"]) & (scores>=high).all(axis=0)] = True
    assert keep[tree["protected"]].all()
    return keep


def tune(trees,probs,train,method):
    def objective(cuts):
        errors,changes = [],0
        for val in train:
            inner = tuple(i for i in train if i!=val)
            t = trees[val]
            keep = decide(t,probs,inner,val,method,cuts)
            errors.append(count_error(t,keep))
            changes += np.count_nonzero(keep!=t["base"])
        return np.mean(errors),changes,abs(cuts[0]-FIXED[0])+abs(cuts[1]-FIXED[1])
    return min(CUTS,key=objective)


def main(only_ambiguous=False):
    trees = {seq["id"]:prepare(seq) for seq in read(DATA/"sequences.json")["sequences"]}
    probs = train_models(trees,only_ambiguous)
    rows,details = [],[]
    for sid,t in trees.items():
        train = tuple(i for i in trees if i!=sid)
        baseline = t["base"]
        ref = match(t["points"][baseline],t["true"],.05)
        assert (baseline.sum(),len(ref))==[(194,161),(187,175),(194,163),(164,148)][sid-1]
        decisions = {"hibrido":(baseline,(None,None))}
        for method in METHODS:
            for tag,cuts in (("fijo",FIXED),("interno",tune(trees,probs,train,method))):
                keep = decide(t,probs,train,sid,method,cuts)
                decisions[method+"_"+tag] = keep,cuts
        for name,(keep,cuts) in decisions.items():
            pairs = match(t["points"][keep],t["true"],.05)
            rows.append(dict(seq=sid,method=name,low=cuts[0],high=cuts[1],
                       protected=int(t["protected"].sum()),ambiguous=int((baseline&~t["protected"]).sum()),
                       external=int((~baseline).sum()),real=len(t["true"]),count=int(keep.sum()),
                       count_error=count_error(t,keep),matched=len(pairs),extra=int(keep.sum())-len(pairs),
                       missing=len(t["true"])-len(pairs),added=int((keep&~baseline).sum()),
                       removed=int((baseline&~keep).sum()),gained=len(pairs.keys()-ref.keys()),
                       lost=len(ref.keys()-pairs.keys())))
        for i,point in enumerate(t["points"]):
            d = dict(seq=sid,idx=i,x=point[0],y=point[1],z=point[2],protected=int(t["protected"][i]))
            for m in METHODS[:2]:
                d[m] = "" if d["protected"] else probs[train,sid,m][i]
            d.update({k:int(v[0][i]) for k,v in decisions.items()})
            details.append(d)
    suffix = "_ambiguos" if only_ambiguous else ""
    save("selectiva_3d"+suffix+".csv",rows)
    save("decisiones_selectivas"+suffix+".csv",details)
    for k in decisions:
        g = [r for r in rows if r["method"]==k]
        print(k,[r["count"] for r in g],np.mean([r["count_error"] for r in g])*100,
              [sum(r[f] for r in g) for f in ("protected","ambiguous","external","matched","extra","missing","added","removed","gained","lost")],
              [(r["low"],r["high"]) for r in g])


if __name__=="__main__":
    main()
    main(only_ambiguous=True)
