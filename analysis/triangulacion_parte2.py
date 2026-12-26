"""Geometría multivista y validación de la Parte 2."""
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from pycocotools import mask
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree

from conteo_parte2 import DATA, OUT, ROOT, SCORE, error, read, track_2d, vote

CACHE = ROOT/".artifacts/g3_p2/pred"
MIN_SIN = np.sin(np.deg2rad(5))


class Cameras:
    def __init__(self, data):
        poses = np.array([f["camera_to_world"] for f in data["frames"]])
        self.t = poses[:, :3, 3]
        self.rot = poses[:, :3, :3]
        self.K = np.array(data["K"])
        self.P = self.K @ self.rot.transpose(0, 2, 1)
        self.inv = self.rot @ np.linalg.inv(self.K)

    def project(self, xyz, frames):
        h = (self.P[frames] @ (xyz-self.t[frames])[..., None])[..., 0]
        return h[..., :2]/h[..., 2:], h[..., 2]

    def rays(self, uv, frames):
        d = (self.inv[frames] @ np.c_[uv, np.ones(len(uv))][..., None])[..., 0]
        return d/np.linalg.norm(d, axis=1, keepdims=True)


def pairs(d):
    i,j = np.triu_indices(len(d),1)
    strength = np.linalg.norm(np.cross(d[i],d[j]),axis=1)
    order = np.argsort(-strength)
    return np.column_stack((i,j))[order[strength[order]>=MIN_SIN]]


def solve(t,d):
    a = np.eye(3)-d[:,:,None]*d[:,None,:]
    b = (a @ t[...,None]).ravel()
    x,_,rank,_ = np.linalg.lstsq(a.reshape(-1,3),b,rcond=None)
    if rank != 3:
        raise ValueError("Rayos degenerados")
    return x


def validate(folder,cam):
    truth = read(folder/"fruits.json")["fruits"]
    visible = {f["fruit_id"]:[] for f in truth}
    for a in read(folder/"annotations.json")["annotations"]:
        if a["area"]>=20:
            visible[a["fruit_id"]].append(a["image_id"]-1)
    errors = []
    for f in truth:
        frames = np.asarray(visible[f["fruit_id"]])
        xyz = np.asarray(f["center"])
        uv,z = cam.project(xyz,frames)
        assert np.all(z>0)
        d = cam.rays(uv,frames)
        valid = pairs(d)
        if len(valid):
            idx = valid[0]
            x = solve(cam.t[frames[idx]],d[idx])
            errors.append(np.linalg.norm(x-xyz))
    assert max(errors)<1e-5
    return dict(total=len(truth),tested=len(errors),max_m=max(errors),median_m=np.median(errors))


if __name__=="__main__" and sys.argv[1:]==["validate"]:
    for folder in sorted(DATA.glob("seq_*")):
        print(folder.name,validate(folder,Cameras(read(folder/"cameras.json"))))


def observations(seq, source, cam):
    folder = DATA/seq["folder"]
    frames = [[] for _ in range(seq["frames"])]
    if source=="rf":
        for n,frame in enumerate(frames):
            preds = read(CACHE/f"{folder.name}_{n:03}.json")["predictions"]
            for p in preds:
                if p["score"]>=SCORE:
                    x,y,w,h = mask.toBbox(p["segmentation"])
                    frame.append(dict(box=[x,y,x+w,y+h],label=p["category_id"],score=p["score"]))
    else:
        centers = {f["fruit_id"]:f["center"] for f in read(folder/"fruits.json")["fruits"]}
        for a in read(folder/"annotations.json")["annotations"]:
            if a["area"]<20:
                continue
            n = a["image_id"]-1
            x,y,w,h = a["bbox"]
            if source=="exact":
                u,v = cam.project(centers[a["fruit_id"]],n)[0]
                x,y = u-w/2,v-h/2
            frames[n].append(dict(box=[x,y,x+w,y+h],label=a["category_id"],score=1.))
    return frames


def seeds(cam, tracks, uv, times, tol, offsets):
    result = []
    for track in tracks:
        ids = np.array([offsets[n]+j for n,j in track])
        f = times[ids]
        d = cam.rays(uv[ids],f)
        ij = pairs(d)
        if not len(ij):
            continue
        # Probar hasta 32 pares distribuidos por ángulo, incluido el mejor.
        ij = ij[np.linspace(0,len(ij)-1,min(len(ij),32),dtype=int)]
        i,j = ij.T
        t = cam.t[f]
        # Punto medio del segmento más corto entre dos rayos.
        r = t[j]-t[i]
        dot = lambda a,b: (a*b).sum(axis=1)
        c = dot(d[i],d[j])
        a = (dot(r,d[i])-c*dot(r,d[j]))/(1-c*c)
        b = c*a-dot(r,d[j])
        xyz = (t[i]+a[:,None]*d[i]+t[j]+b[:,None]*d[j])/2
        proj,z = cam.project(xyz[:,None,:],f)
        err = np.linalg.norm(proj-uv[ids],axis=2)/tol[ids]
        ok = (err<1)&(z>0)
        support = ok.sum(axis=1)
        k = np.lexsort((np.median(err,axis=1),-support))[0]
        if support[k]>=3:
            result.append(xyz[k])
    return np.array(result).reshape(-1,3)


def fuse_centers(cam, centers, groups, uv, times, tol, radius):
    """Fusiona centros refinados solo si un ajuste común explica ambos grupos."""
    centers = np.asarray(centers).reshape(-1, 3)
    if not len(centers):
        return centers
    active = np.ones(len(centers), bool)
    neighbors = cKDTree(centers).query_pairs(radius)
    for i,j in sorted(neighbors, key=lambda p: (np.linalg.norm(centers[p[0]]-centers[p[1]]), p)):
        if not active[i] or not active[j] or np.linalg.norm(centers[i]-centers[j]) > radius:
            continue
        left, right = groups[i], groups[j]
        if np.intersect1d(times[left], times[right]).size:
            continue
        ids = np.r_[left, right]
        def residual(x):
            return ((cam.project(x,times[ids])[0]-uv[ids])/tol[ids,None]).ravel()
        start = (len(left)*centers[i]+len(right)*centers[j])/len(ids)
        x = least_squares(residual,start,loss="soft_l1",max_nfev=12).x
        p,z = cam.project(x,times[ids])
        ok = (z>0)&(np.linalg.norm(p-uv[ids],axis=1)<tol[ids])
        if min(ok[:len(left)].mean(),ok[len(left):].mean()) >= .8:
            centers[i] = x
            groups[i] = ids
            active[j] = False
    return centers[active]


def reconstruct(cam,frames,tracks, *, min_views=3, return_support=False,
                radius=.035, joint=False, return_frames=False, audit=None):
    """Filtra por vistas distintas después de la asignación global."""
    if min_views < 3:
        raise ValueError("Se requieren al menos tres vistas para generar candidatos")
    offsets = np.cumsum([0]+list(map(len,frames)))
    times = np.repeat(np.arange(len(frames)),np.diff(offsets))
    boxes = np.array([d["box"] for frame in frames for d in frame]).reshape(-1,4)
    uv = (boxes[:,:2]+boxes[:,2:])/2
    tol = np.maximum(3.,.35*np.sqrt(np.prod(boxes[:,2:]-boxes[:,:2],axis=1)))
    candidates = seeds(cam,tracks,uv,times,tol,offsets)
    if audit is not None:
        audit.update(seeds=candidates, times=times, uv=uv, tol=tol)
    if not len(candidates):
        if return_frames:
            return candidates, np.zeros((0,len(frames)),bool)
        return (candidates,np.zeros(0,dtype=int)) if return_support else candidates
    # Reunir evidencia de toda la vuelta para cada hipótesis.
    obs = np.full((len(candidates),len(frames)),-1,int)
    for n,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
        if hi==lo:
            continue
        p,z = cam.project(candidates,n)
        dist,j = cKDTree(uv[lo:hi]).query(p)
        good = (z>0)&(dist<tol[lo+j])
        obs[good,n] = lo+j[good]
    used = np.zeros(len(uv),bool)
    centers = []
    groups = []
    for k in np.argsort(-(obs>=0).sum(axis=1),kind="stable"):
        ids = obs[k,obs[k]>=0]
        free = ids[~used[ids]]
        if len(free)<3 or len(free)<.6*len(ids):
            continue
        # Evitar dos centros para fragmentos con reproyecciones casi idénticas.
        if not joint and centers and np.min(np.linalg.norm(np.asarray(centers)-candidates[k],axis=1))<radius:
            continue
        def residual(x):
            return ((cam.project(x,times[free])[0]-uv[free])/tol[free,None]).ravel()
        x = least_squares(residual,candidates[k],loss="soft_l1",max_nfev=12).x
        p,z = cam.project(x,times[free])
        good = free[(z>0)&(np.linalg.norm(p-uv[free],axis=1)<tol[free])]
        if len(good)>=3 and len(pairs(cam.rays(uv[good],times[good]))):
            centers.append(x)
            groups.append(good)
            used[good] = True
    centers = np.asarray(centers).reshape(-1,3)
    if audit is not None:
        audit["refined"] = centers.copy()
    if joint:
        centers = fuse_centers(cam,centers,groups,uv,times,tol,radius)
    # Asignación uno a uno por vista con opción explícita de ausencia.
    support = [[] for _ in centers]
    for n,(lo,hi) in enumerate(zip(offsets,offsets[1:])):
        p,z = cam.project(centers,n)
        cost = np.linalg.norm(p[:,None,:]-uv[lo:hi],axis=2)/tol[lo:hi]
        cost[z<=0] = 2
        i,j = linear_sum_assignment(np.hstack((cost,np.ones((len(centers),len(centers))))))
        for a,b in zip(i,j):
            if b<hi-lo and cost[a,b]<1:
                support[a].append(lo+b)
    keep = [i for i,s in enumerate(support) if len(s)>=min_views and len(pairs(cam.rays(uv[s],times[s])))]
    if audit is not None:
        audit.update(fused=centers, support=support, keep=keep)
    if return_frames:
        seen = np.zeros((len(keep),len(frames)),bool)
        for row,i in enumerate(keep):
            seen[row,times[support[i]]] = True
        return centers[keep],seen
    if return_support:
        return centers[keep], np.array([len(support[i]) for i in keep],dtype=int)
    return centers[keep]


def run(source):
    rows = []
    predictions = []
    for seq in read(DATA/"sequences.json")["sequences"]:
        folder = DATA/seq["folder"]
        cam = Cameras(read(folder/"cameras.json"))
        frames = observations(seq,source,cam)
        label,_ = vote(frames)
        start = perf_counter()
        tracks = track_2d(frames,return_indices=True)
        xyz = reconstruct(cam,frames,tracks)
        elapsed = perf_counter()-start
        fruits = read(folder/"fruits.json")["fruits"]
        true = np.array([f["center"] for f in fruits])
        dist = np.linalg.norm(xyz[:,None,:]-true,axis=2)
        i,j = linear_sum_assignment(np.where(dist<=.05,dist,1000.))
        matched = dist[i,j][dist[i,j]<=.05]
        row = dict(seq=seq["id"],real=len(true),label=label,peak=max(map(len,frames)),
                   tracks=len(tracks),count=len(xyz),matched_5cm=len(matched),
                   median_mm=float(np.median(matched)*1000) if len(matched) else None,
                   seconds=round(elapsed,3))
        for key in ("peak","tracks","count"):
            row[key+"_error"] = error([row[key] if label==c else 0 for c in range(1,5)],
                                      [sum(f["category_id"]==c for f in fruits) for c in range(1,5)])
        predictions.extend(dict(sequence_id=seq["id"],category_id=c,count=len(xyz) if c==label else 0)
                           for c in range(1,5))
        rows.append(row)
        print(source,row,flush=True)
    (OUT/f"triangulacion_{source}.json").write_text(json.dumps(rows,indent=2)+"\n")
    if source=="rf":
        (OUT/"conteo_3d_rf.json").write_text(json.dumps(predictions,indent=2)+"\n")


if __name__=="__main__":
    for source in sys.argv[1:]:
        if source in ("exact","gt","rf"):
            run(source)
