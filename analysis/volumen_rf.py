"""Votación volumétrica de rayos RF-DETR sin identidades reales."""
import csv
from time import perf_counter

import cv2
import numpy as np
from pycocotools import mask
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from profundidad_rf import CACHE, DATA, OUT, Cameras, match, read
from conteo_parte2 import ROOT, error, vote

WORK = ROOT/".artifacts/volumen_rf"
STEP = .02
ORIGIN = np.array([-2.,-2.,0.])
SHAPE = (200,200,180)


def prepare(seq):
    path = WORK/(seq["folder"]+".npz")
    if path.exists():
        return dict(np.load(path))
    records = []
    frames = []
    for n in range(seq["frames"]):
        preds = read(CACHE/f"{seq['folder']}_{n:03}.json")["predictions"]
        frames.append([dict(label=p["category_id"],score=p["score"]) for p in preds if p["score"]>=.3])
        for p in preds:
            if p["score"]<.05:
                continue
            seg = p["segmentation"]
            x,y,w,h = map(int,mask.toBbox(seg))
            crop = mask.decode(seg)[y:y+h,x:x+w]
            contours,_ = cv2.findContours(crop,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            (u,v),_ = cv2.minEnclosingCircle(np.concatenate(contours))
            records.append((n,x+u,y+v,max(3.,.35*np.sqrt(w*h)),p["score"]))
    a = np.array(records)
    data = dict(t=a[:,0].astype(int),uv=a[:,1:3],tol=a[:,3],score=a[:,4],label=vote(frames)[0])
    WORK.mkdir(exist_ok=True,parents=True)
    np.savez(path,**data)
    return data


def prepare_all():
    for seq in read(DATA/"sequences.json")["sequences"]:
        print(seq["id"],len(prepare(seq)["t"]),flush=True)


def volume(cam,d,save=None):
    grid = np.zeros(SHAPE,np.float32)
    rays = cam.rays(d["uv"],d["t"])
    stride = np.prod(SHAPE[1:]),SHAPE[2],1
    # Recorrer en pasos de 1 cm. El máximo por celda evita votar dos veces
    # desde la misma cámara, incluso con máscaras duplicadas.
    limit = np.max(np.linalg.norm(cam.t-ORIGIN,axis=1))+np.linalg.norm(np.array(SHAPE)*STEP)
    depth = np.arange(.01,limit,.01)
    flat = grid.ravel()
    view = np.zeros_like(flat)
    for n,t in enumerate(cam.t):
        ids = np.flatnonzero(d["t"]==n)
        coords = ((t-ORIGIN)+rays[ids,None,:]*depth[None,:,None])/STEP
        i,j = np.where(((coords>=0)&(coords<SHAPE)).all(axis=2))
        ix = coords[i,j].astype(int)@stride
        np.maximum.at(view,ix,d["score"][ids[i]])
        touched = np.unique(ix)
        flat[touched] += view[touched]
        view[touched] = 0
    smooth = gaussian_filter(grid,sigma=.8)
    if save is not None:
        np.save(save,smooth)
    peaks = np.argwhere((smooth>=.22)&(smooth==maximum_filter(smooth,size=5)))
    values = smooth[tuple(peaks.T)]
    order = np.argsort(-values,kind="stable")[:2500]
    return ORIGIN+(peaks[order]+.5)*STEP,values[order]


def assignments(cam,d,points,factor=1):
    obs = np.full((len(points),len(cam.t)),-1,int)
    for n in range(len(cam.t)):
        ids = np.flatnonzero(d["t"]==n)
        if not len(ids):
            continue
        uv,z = cam.project(points,n)
        dist,j = cKDTree(d["uv"][ids]).query(uv)
        good = (z>0)&(dist<factor*d["tol"][ids[j]])
        obs[good,n] = ids[j[good]]
    return obs


def refine(cam,d,points):
    for factor in (1.3,1.):
        obs = assignments(cam,d,points,factor)
        out = []
        for x,row in zip(points,obs):
            ids = row[row>=0]
            if len(ids)<5 or np.sum(d["score"][ids]>=.3)<2:
                continue
            t = d["t"][ids]
            weight = np.sqrt(d["score"][ids,None])
            def residual(y):
                p,_ = cam.project(y,t)
                return ((p-d["uv"][ids])*weight/d["tol"][ids,None]).ravel()
            y = least_squares(residual,x,loss="soft_l1",f_scale=.3,max_nfev=12).x
            if np.linalg.norm(y-x)<.08:
                out.append(y)
        points = np.array(out).reshape(-1,3)
    return points


def select(cam,d,points):
    obs = assignments(cam,d,points)
    options = []
    for x,row in zip(points,obs):
        ids = row[row>=0]
        p,_ = cam.project(x,d["t"][ids])
        err = np.linalg.norm(p-d["uv"][ids],axis=1)/d["tol"][ids]
        value = d["score"][ids]*(1-err**2)
        options.append((value.sum(),x,ids,value))
    used = np.zeros(len(d["t"]),bool)
    result = []
    for _,x,ids,value in sorted(options,key=lambda o:-o[0]):
        available = ~used[ids]
        free = ids[available]
        strong = int(np.sum(d["score"][free]>=.30))
        if len(free)<max(5,.6*len(ids)) or strong<2:
            continue
        rays = cam.rays(d["uv"][free],d["t"][free])
        if np.min(np.abs(rays@rays.T))>=np.cos(np.deg2rad(10)):
            continue
        if result and min(np.linalg.norm(x-a[0]) for a in result)<.045:
            continue
        result.append((x,len(free),strong,value[available].sum()))
        used[free] = True
    return result


def variants(base,centers):
    xyz = np.array([c[0] for c in centers]).reshape(-1,3)
    n,s,q = (np.array([c[i] for c in centers]) for i in (1,2,3))
    for minimum in (5,6,7,8,9,10,12):
        yield f"vistas{minimum}",xyz[n>=minimum]
    for threshold in (2.,3.,4.,5.):
        yield f"calidad{int(threshold)}",xyz[q>=threshold]
    # Asociar uno a uno a 7,5 cm. No modificar la posición de los centros base.
    paired = match(base,xyz,.075)
    unmatched = np.ones(len(xyz),bool)
    unmatched[list(paired)] = False
    novel = unmatched & (cKDTree(base).query(xyz)[0]>.065)
    for threshold in (2.,3.,4.,5.):
        extra = xyz[novel&(q>=threshold)&(n>=6)]
        yield f"rescate{int(threshold)}",np.vstack((base,extra))
    common = np.zeros(len(base),bool)
    common[[i for i,_ in paired.values()]] = True
    yield "acuerdo",base[common]


def main():
    rows,positions = [],[]
    with (OUT/"hibrido_xyz.csv").open() as f:
        baseline = list(csv.DictReader(f))
    for seq in read(DATA/"sequences.json")["sequences"]:
        sid = seq["id"]
        folder = DATA/seq["folder"]
        cam = Cameras(read(folder/"cameras.json"))
        base = np.array([[float(r[k]) for k in "xyz"] for r in baseline if int(r["seq"])==sid])
        data = prepare(seq)
        candidates = [("base",base,0.)]
        for mode,cut in [("fuertes",.30),("todos",.05)]:
            start = perf_counter()
            d = {k:data[k][data["score"]>=cut] for k in ("uv","score","tol","t")}
            points,_ = volume(cam,d)
            centers = select(cam,d,refine(cam,d,points))
            elapsed = perf_counter()-start
            print(sid,mode,len(points),len(centers),round(elapsed,2),flush=True)
            positions.extend(dict(seq=sid,mode=mode,x=x,y=y,z=z,views=n,strong=s,quality=q)
                             for (x,y,z),n,s,q in centers)
            candidates.extend((mode+"_"+name,xyz,elapsed) for name,xyz in variants(base,centers))
        fruits = read(folder/"fruits.json")["fruits"]
        true = np.array([f["center"] for f in fruits])
        counts = [sum(f["category_id"]==k for f in fruits) for k in range(1,5)]
        ref = match(base,true,.05)
        assert (len(base),len(ref))==[(194,161),(187,175),(194,163),(164,148)][sid-1]
        for method,points,elapsed in candidates:
            paired = match(points,true,.05)
            pred = [len(points) if k==data["label"] else 0 for k in range(1,5)]
            rows.append(dict(seq=sid,method=method,real=len(true),count=len(points),
                count_error=error(pred,counts),matched=len(paired),extra=len(points)-len(paired),
                missing=len(true)-len(paired),gained=len(paired.keys()-ref.keys()),
                lost=len(ref.keys()-paired.keys()),seconds=round(elapsed,3)))
    for name,table in [("volumen_rf",rows),("volumen_xyz",positions)]:
        with (OUT/(name+".csv")).open("w",encoding="utf-8",newline="") as file:
            writer = csv.DictWriter(file,fieldnames=table[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    for key in dict.fromkeys(r["method"] for r in rows):
        g = [r for r in rows if r["method"]==key]
        print(key,[r["count"] for r in g],round(np.mean([r["count_error"] for r in g])*100,3),
              [sum(r[k] for r in g) for k in ("matched","extra","gained","lost")])


if __name__=="__main__":
    main()
