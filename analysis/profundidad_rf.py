"""Refina posiciones conservando exactamente un centro por índice original."""
import csv
from collections import defaultdict

import cv2
import numpy as np
from pycocotools import mask
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree

from triangulacion_parte2 import CACHE, DATA, OUT, SCORE, Cameras, read, reconstruct, track_2d


def observations(seq):
    frames = []
    for n in range(seq["frames"]):
        frame = []
        for p in read(CACHE/f"{seq['folder']}_{n:03}.json")["predictions"]:
            if p["score"] < SCORE:
                continue
            seg = p["segmentation"]
            x,y,w,h = map(int,mask.toBbox(seg))
            crop = mask.decode(seg)[y:y+h,x:x+w]
            contours,_ = cv2.findContours(crop,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
            (u,v),_ = cv2.minEnclosingCircle(np.concatenate(contours))
            cx,cy = x+u,y+v
            frame.append(dict(box=[cx-w/2,cy-h/2,cx+w/2,cy+h/2],
                              score=p["score"],label=p["category_id"]))
        frames.append(frame)
    return frames


def fit(cam,x,ids,audit,angular=False):
    f = audit["times"][ids]
    uv = audit["uv"][ids]
    scale = audit["tol"][ids,None]
    d = cam.rays(uv,f)
    # El eje peor condicionado es el de menor paralaje.
    axis = np.linalg.eigh(d.T@d)[1][:,-1]
    leverage = np.linalg.norm(np.cross(d,axis),axis=1)
    weights = np.sqrt(.25+leverage)[:,None] if angular else 1.
    def residual(point):
        return ((cam.project(point,f)[0]-uv)*weights/scale).ravel()
    result = least_squares(residual,x,loss="soft_l1",f_scale=.35,max_nfev=20)
    p,z = cam.project(result.x,f)
    ok = (z>0)&(np.linalg.norm(p-uv,axis=1)<scale[:,0])
    if ok.sum()>=max(6,.8*len(ids)) and np.linalg.norm(result.x-x)<=.15:
        return result.x
    return x


def explore(cam,xyz,groups,audit):
    """Busca apoyos no asignados a lo largo de la dirección de menor paralaje."""
    uv,t,tol = (audit[k] for k in ("uv","times","tol"))
    free = np.ones(len(uv),bool)
    free[np.concatenate(groups)] = False
    # Evaluar desplazamientos de 1 cm en ambos sentidos.
    shifts = np.arange(-15,16)*.01
    axes = []
    for ids in groups:
        d = cam.rays(uv[ids],t[ids])
        axes.append(np.linalg.eigh(d.T@d)[1][:,-1])
    points = xyz[:,None,:]+np.asarray(axes)[:,None,:]*shifts[None,:,None]
    merit = np.zeros(points.shape[:2])
    available = np.full((len(xyz),len(shifts),len(cam.t)),-1,int)
    owner = np.full((len(xyz),len(cam.t)),-1,int)
    for k,ids in enumerate(groups):
        owner[k,t[ids]] = ids
    for n in range(len(cam.t)):
        p,z = cam.project(points,n)
        assigned = owner[:,n]>=0
        ids = owner[assigned,n]
        err = np.linalg.norm(p[assigned]-uv[ids,None],axis=2)/tol[ids,None]
        merit[assigned] += np.maximum(0,1-err**2)
        candidates = np.flatnonzero(free & (t==n))
        if not len(candidates):
            continue
        dist,j = cKDTree(uv[candidates]).query(p)
        ref = candidates[j]
        err = dist/tol[ref]
        valid = (~assigned[:,None])&(z>0)&(err<1)
        available[:,:,n] = np.where(valid,ref,-1)
        merit += np.where(valid,1-err**2,0)
    merit -= np.abs(shifts)*4
    best = merit.argmax(axis=1)
    # Una detección libre se reserva solo para la mejor reproyección.
    bids = {}
    for k,b in enumerate(best):
        ids = available[k,b]
        ids = ids[ids>=0]
        if not len(ids):
            continue
        p,_ = cam.project(points[k,b],t[ids])
        for i,cost in zip(ids,np.linalg.norm(p-uv[ids],axis=1)/tol[ids]):
            bids[i] = min((cost,k),bids.get(i,(np.inf,-1)))
    extra = defaultdict(list)
    for i,(_,k) in bids.items():
        extra[k].append(i)
    refined = []
    for k,ids in enumerate(groups):
        augmented = np.r_[ids,np.array(extra[k],dtype=int)]
        candidate = fit(cam,points[k,best[k]],augmented,audit)
        p,z = cam.project(candidate,t[ids])
        ok = (z>0)&(np.linalg.norm(p-uv[ids],axis=1)<tol[ids])
        if ok.sum()<max(6,.8*len(ids)) or np.linalg.norm(candidate-xyz[k])>.15:
            candidate = xyz[k]
        refined.append(candidate)
    return np.array(refined)


def match(points,true,radius):
    dist = np.linalg.norm(points[:,None]-true,axis=2)
    i,j = linear_sum_assignment(np.where(dist<=radius,dist,1000.))
    return {int(b):(int(a),dist[a,b]) for a,b in zip(i,j) if dist[a,b]<=radius}


def evaluate(seq):
    folder = DATA/seq["folder"]
    frames = observations(seq)
    cam = Cameras(read(folder/"cameras.json"))
    audit = {}
    xyz = reconstruct(cam,frames,track_2d(frames,return_indices=True),min_views=6,
                      radius=.100,joint=True,audit=audit)
    groups = [np.array(audit["support"][i]) for i in audit["keep"]]
    results = {"base":xyz}
    for name in ("robusto","angular"):
        results[name] = np.array([fit(cam,x,s,audit,name=="angular") for x,s in zip(xyz,groups)])
    results["busqueda"] = explore(cam,xyz,groups,audit)
    fruits = read(folder/"fruits.json")["fruits"]
    true = np.array([f["center"] for f in fruits])
    base = match(xyz,true,.05)
    assert (len(xyz),len(base))==[(185,160),(187,164),(179,155),(159,118)][seq["id"]-1]
    rows = []
    for name,points in results.items():
        assert points.shape==xyz.shape and np.isfinite(points).all()
        current = match(points,true,.05)
        fixed = [np.linalg.norm(points[i]-true[j])*1000 for j,(i,_) in base.items()]
        row = dict(seq=seq["id"],method=name,count=len(points),matched=len(current),
                   gained=len(current.keys()-base.keys()),lost=len(base.keys()-current.keys()),
                   at30=len(match(points,true,.03)),at75=len(match(points,true,.075)),
                   median_mm=round(float(np.median(fixed)),3),p90_mm=round(float(np.percentile(fixed,90)),3))
        print(row,flush=True)
        rows.append(row)
    coords = [dict(seq=seq["id"],center_id=i,method=name,x=x,y=y,z=z)
              for name,points in results.items() for i,(x,y,z) in enumerate(points)]
    return rows,coords


if __name__=="__main__":
    tables = [[],[]]
    for seq in read(DATA/"sequences.json")["sequences"]:
        for table,rows in zip(tables,evaluate(seq)):
            table.extend(rows)
    for name,table in zip(("profundidad_rf","posiciones_rf"),tables):
        with (OUT/(name+".csv")).open("w",newline="",encoding="utf-8") as file:
            writer = csv.DictWriter(file,fieldnames=table[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
