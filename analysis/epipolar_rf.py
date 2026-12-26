"""Triangulación epipolar directa de máscaras RF-DETR sin seguimiento temporal."""
import csv
from collections import defaultdict
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree

from conteo_parte2 import error, geometry, vote
from profundidad_rf import DATA, OUT, Cameras, match, observations, read

GAPS = (4, 8, 12, 18, 24, 32, 40, 50)
LIMITS = range(4, 13)


def pair_points(cam, i, j, a, b):
    # F = inv(K)^T Rj^T [ti-tj]x Ri inv(K)
    x,y,z = cam.t[i]-cam.t[j]
    cross = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    F = cam.inv[j].T @ cross @ cam.inv[i]
    p = np.c_[a,np.ones(len(a))]
    q = np.c_[b,np.ones(len(b))]
    lines_b,lines_a = p@F.T,q@F
    residual = np.abs(lines_b@q.T)
    scale = np.minimum(np.linalg.norm(lines_b[:,:2],axis=1)[:,None],
                       np.linalg.norm(lines_a[:,:2],axis=1))
    u,v = np.where(residual < 3*scale)
    da,db = cam.rays(a[u],i),cam.rays(b[v],j)
    c = (da*db).sum(axis=1)
    r = cam.t[j]-cam.t[i]
    sa = (da@r-c*(db@r))/np.maximum(1-c*c,1e-12)
    sb = c*sa-db@r
    valid = (sa>0)&(sb>0)&(np.abs(c)<np.cos(np.deg2rad(8)))
    return ((cam.t[i]+sa[:,None]*da+cam.t[j]+sb[:,None]*db)/2)[valid]


def reconstruct_direct(cam,frames):
    uv,diam = geometry([d for f in frames for d in f])
    times = np.repeat(np.arange(len(frames)),list(map(len,frames)))
    tol = np.maximum(3.,.35*diam)
    offsets = np.cumsum([0]+list(map(len,frames)))
    slices = [slice(a,b) for a,b in zip(offsets,offsets[1:])]
    seeds = np.vstack([pair_points(cam,i,j,uv[slices[i]],uv[slices[j]])
                       for i in range(len(frames)) for gap in GAPS
                       for j in [(i+gap)%len(frames)]])
    # Un representante por vóxel de 1 cm para limitar hipótesis redundantes.
    _,idx = np.unique(np.round(seeds/.01),axis=0,return_index=True)
    candidates = seeds[idx]
    obs = np.full((len(candidates),len(frames)),-1,dtype=np.int32)
    quality = np.zeros(len(candidates))
    for n,s in enumerate(slices):
        if not len(uv[s]):
            continue
        p,z = cam.project(candidates,n)
        dist,j = cKDTree(uv[s]).query(p)
        ids = s.start+j
        e = dist/tol[ids]
        ok = (z>0)&(e<1)
        obs[ok,n] = ids[ok]
        quality[ok] += 1-e[ok]**2
    used = np.zeros(len(uv),bool)
    centers = []
    for k in np.argsort(-quality,kind="stable"):
        if quality[k]<2.5:
            break
        ids = obs[k,obs[k]>=0]
        free = ids[~used[ids]]
        if len(free)<4 or len(free)<.60*len(ids):
            continue
        if centers and np.min(np.linalg.norm(np.asarray(centers)-candidates[k],axis=1))<.045:
            continue
        def residual(x):
            p,_ = cam.project(x,times[free])
            return ((p-uv[free])/tol[free,None]).ravel()
        x = least_squares(residual,candidates[k],loss="soft_l1",f_scale=.35,max_nfev=15).x
        p,z = cam.project(x,times[free])
        good = free[(z>0)&(np.linalg.norm(p-uv[free],axis=1)<tol[free])]
        if len(good)<4:
            continue
        if centers and np.min(np.linalg.norm(np.asarray(centers)-x,axis=1))<.045:
            continue
        centers.append(x)
        used[good] = True
    centers = np.asarray(centers).reshape(-1,3)
    support = [[] for _ in centers]
    for n,s in enumerate(slices):
        p,z = cam.project(centers,n)
        costs = np.linalg.norm(p[:,None]-uv[s],axis=2)/tol[s]
        costs[z<=0] = 2
        a,b = linear_sum_assignment(np.hstack((costs,np.ones((len(centers),len(centers))))))
        for i,j in zip(a,b):
            if j<costs.shape[1] and costs[i,j]<1:
                support[i].append(s.start+j)
    counts = np.zeros(len(centers),int)
    for k,ids in enumerate(support):
        if len(ids)<4:
            continue
        rays = cam.rays(uv[ids],times[ids])
        if np.min(np.abs(rays@rays.T))<np.cos(np.deg2rad(8)):
            counts[k] = len(ids)
    return centers,counts,len(seeds),len(candidates)


def main():
    groups = defaultdict(list)
    positions = []
    with (OUT/"sustitucion_rf.csv").open() as f:
        baseline = {int(r["seq"]):r for r in csv.DictReader(f) if r["method"]=="multivista_cerca"}
    for seq in read(DATA/"sequences.json")["sequences"]:
        sid = seq["id"]
        folder = DATA/seq["folder"]
        frames = observations(seq)
        cam = Cameras(read(folder/"cameras.json"))
        label,_ = vote(frames)
        start = perf_counter()
        xyz,support,seeds,unique = reconstruct_direct(cam,frames)
        elapsed = perf_counter()-start
        fruits = read(folder/"fruits.json")["fruits"]
        true = np.array([f["center"] for f in fruits])
        counts = [sum(f["category_id"]==k for f in fruits) for k in range(1,5)]
        for point,n in zip(xyz,support):
            if n>=min(LIMITS):
                positions.append(dict(seq=sid,category=label,views=n,x=point[0],y=point[1],z=point[2]))
        for minimum in LIMITS:
            points = xyz[support>=minimum]
            pred = [len(points) if k==label else 0 for k in range(1,5)]
            matched = len(match(points,true,.05))
            groups[minimum].append(dict(seq=sid,minimum=minimum,real=len(true),count=len(points),
                count_error=error(pred,counts),matched=matched,extra=len(points)-matched,
                missing=len(true)-matched,at30=len(match(points,true,.03)),
                reference=int(baseline[sid]["count"]),reference_matched=int(baseline[sid]["matched"]),
                pairs=seeds,unique=unique,seconds=round(elapsed,3)))
        print(sid,seeds,unique,elapsed,flush=True)
    for name,rows in [("epipolar_rf",[r for g in groups.values() for r in g]),("epipolar_xyz",positions)]:
        with (OUT/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for m,g in groups.items():
        print(m,[r["count"] for r in g],mean(r["count_error"] for r in g)*100,
              [sum(r[k] for r in g) for k in ("matched","extra","missing","at30")])
    held = []
    for sid in baseline:
        best = min(groups,key=lambda m:mean(r["count_error"] for r in groups[m] if r["seq"]!=sid))
        test = next(r for r in groups[best] if r["seq"]==sid)
        print(sid,best,test["count"])
        held.append(test["count_error"])
    print("LOO",mean(held))


if __name__=="__main__":
    main()
