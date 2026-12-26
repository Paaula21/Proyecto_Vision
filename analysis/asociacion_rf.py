"""Asociación de tramos separados sobre los centros refinados de RF-DETR."""
import csv
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree

from conteo_parte2 import error, geometry, vote
from profundidad_rf import DATA, OUT, Cameras, match, observations, read, track_2d


def reference(sid):
    with (OUT/"posiciones_rf.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["seq"])==sid and r["method"]=="busqueda"]
    assert [int(r["center_id"]) for r in rows]==list(range(len(rows)))
    return np.array([[float(r[k]) for k in "xyz"] for r in rows])


class Association:
    def __init__(self, cam, frames, xyz):
        self.cam = cam
        self.t = np.repeat(np.arange(len(frames)), list(map(len,frames)))
        self.uv,diam = geometry([d for f in frames for d in f])
        self.tol = np.maximum(3.,.35*diam)
        self.score = np.array([d["score"] for f in frames for d in f])
        self.d = cam.rays(self.uv,self.t)
        self.xyz = xyz
        self.groups = [[] for _ in xyz]
        self.free = np.ones(len(self.t),bool)
        offset = 0
        for n,frame in enumerate(frames):
            ids = np.arange(offset,offset+len(frame))
            offset += len(frame)
            p,z = cam.project(xyz,n)
            cost = np.linalg.norm(p[:,None]-self.uv[ids],axis=2)/self.tol[ids]
            cost[z<=0] = 2
            i,j = linear_sum_assignment(np.hstack((cost,np.ones((len(xyz),len(xyz))))))
            for a,b in zip(i,j):
                if b<len(frame) and cost[a,b]<1:
                    self.groups[a].append(ids[b])
                    self.free[ids[b]] = False
        self.groups = [np.array(g,dtype=int) for g in self.groups]
        residual = [[] for _ in frames]
        for i in np.flatnonzero(self.free):
            n = self.t[i]
            residual[n].append(dict(frames[n][i-np.searchsorted(self.t,n)],idx=i))
        self.segments = [np.array([residual[n][j]["idx"] for n,j in track])
                         for track in track_2d(residual,return_indices=True,min_length=2)]

    def fit(self,x,ids):
        def residual(q):
            p,_ = self.cam.project(q,self.t[ids])
            return ((p-self.uv[ids])/self.tol[ids,None]).ravel()
        return least_squares(residual,x,loss="soft_l1",f_scale=.35,max_nfev=15).x

    def errors(self,x,ids):
        p,z = self.cam.project(x,self.t[ids])
        return np.where(z>0,np.linalg.norm(p-self.uv[ids],axis=-1)/self.tol[ids],np.inf)

    def merge(self, fraction, *, return_groups=False):
        centers = self.xyz.copy()
        groups = self.groups.copy()
        active = np.ones(len(centers),bool)
        neighbors = cKDTree(centers).query_pairs(.15)
        for i,j in sorted(neighbors,key=lambda k:(np.linalg.norm(centers[k[0]]-centers[k[1]]),k)):
            if not active[i] or not active[j]:
                continue
            a,b = groups[i],groups[j]
            if min(len(a),len(b))<3 or np.intersect1d(self.t[a],self.t[b]).size:
                continue
            ids = np.r_[a,b]
            x = self.fit((centers[i]+centers[j])/2,ids)
            if min(np.mean(self.errors(x,g)<1) for g in (a,b))>=fraction:
                groups[i],centers[i],active[j] = ids,x,False
        if return_groups:
            return centers[active], [groups[i] for i in np.flatnonzero(active)]
        return centers[active]

    def proposals(self):
        # Pares de tramos disjuntos, con al menos dos imágenes ausentes entre ellos.
        seg = self.segments
        if len(seg)<2:
            return []
        mids = np.array([s[len(s)//2] for s in seg])
        starts = np.array([self.t[s[0]] for s in seg])
        ends = np.array([self.t[s[-1]] for s in seg])
        i,j = np.triu_indices(len(seg),1)
        good = (starts[j]-ends[i]>=3) | (starts[i]-ends[j]>=3)
        i,j = i[good],j[good]
        a,b = mids[i],mids[j]
        da,db = self.d[a],self.d[b]
        ta,tb = self.cam.t[self.t[a]],self.cam.t[self.t[b]]
        dot = lambda x,y: (x*y).sum(axis=1)
        c = dot(da,db)
        u = (dot(tb-ta,da)-c*dot(tb-ta,db))/np.maximum(1-c*c,1e-10)
        v = c*u-dot(tb-ta,db)
        pa,pb = ta+u[:,None]*da,tb+v[:,None]*db
        valid = (u>0)&(v>0)&(np.abs(c)<np.cos(np.deg2rad(10)))&(np.linalg.norm(pa-pb,axis=1)<.04)
        x = (pa[valid]+pb[valid])/2
        left,right = i[valid],j[valid]
        # Exigir compatibilidad con los extremos de ambos tramos.
        seeds = np.column_stack([[seg[k][pos] for k in side] for side in (left,right) for pos in (0,-1)]).astype(int)
        ok = (self.errors(x[:,None],seeds)<1.25).sum(axis=1)>=3
        return [(p,seg[l],seg[r]) for p,l,r in zip(x[ok],left[ok],right[ok])]

    def recover(self, *, return_ids=False, include_near=False):
        candidates = []
        free = np.flatnonzero(self.free)
        for point,a,b in self.proposals():
            ids = np.r_[a,b]
            x = self.fit(point,ids)
            if min(np.sum(self.errors(x,g)<1) for g in (a,b))<2:
                continue
            if not include_near and np.min(np.linalg.norm(self.xyz-x,axis=1))<.055:
                continue
            err = self.errors(x,free)
            near = free[err<1]
            if len(near)<6:
                continue
            order = near[np.argsort(err[err<1])]
            ids = order[np.unique(self.t[order],return_index=True)[1]]
            if len(ids)<6:
                continue
            x = self.fit(x,ids)
            e = self.errors(x,ids)
            inliers = ids[e<1]
            if len(inliers)>=6 and min(len(np.intersect1d(g,inliers)) for g in (a,b))>=2:
                candidates.append((len(inliers),np.median(e[e<1]),x,inliers))
        used = ~self.free.copy()
        centers = [] if include_near else list(self.xyz)
        accepted = []
        for n,med,x,ids in sorted(candidates,key=lambda r:(-r[0],r[1])):
            if used[ids].any() or (centers and np.min(np.linalg.norm(centers-x,axis=1))<.055):
                continue
            centers.append(x)
            used[ids] = True
            direction = self.d[ids]
            angle = np.degrees(np.arccos(np.clip(np.abs(direction@direction.T).min(),0,1)))
            accepted.append((x,n,med,np.median(self.score[ids]),angle))
            if return_ids:
                accepted[-1] += (ids,)
        return accepted


def evaluate(seq):
    folder = DATA/seq["folder"]
    frames = observations(seq)
    label,_ = vote(frames)
    base = reference(seq["id"])
    model = Association(Cameras(read(folder/"cameras.json")),frames,base)
    merged = model.merge(.8)
    recovered = model.recover()
    variants = {"base":base,"fusion":merged,"fusion60":model.merge(.6)}
    for name,n,limit,score,angle in [
            ("amplia",6,1.,0,0),("estricta",6,.5,0,0),("ocho",8,.5,0,0),
            ("confianza",6,.5,.5,0),("angular",6,.5,0,30),
            ("consenso",6,.5,.5,30),("alta",6,.5,.6,30)]:
        extra = np.array([x for x,k,e,s,a in recovered
                          if k>=n and e<=limit and s>=score and a>=angle]).reshape(-1,3)
        variants[name] = np.vstack((base,extra))
        combined = variants["fusion60"]
        if len(extra):
            extra = extra[cKDTree(combined).query(extra)[0]>=.055]
        variants["fusion60_"+name] = np.vstack((combined,extra))
    fruits = read(folder/"fruits.json")["fruits"]
    true = np.array([f["center"] for f in fruits])
    counts = [sum(f["category_id"]==k for f in fruits) for k in range(1,5)]
    original = match(base,true,.05)
    assert (len(base),len(original))==[(185,160),(187,166),(179,158),(159,121)][seq["id"]-1]
    for name,points in variants.items():
        current = match(points,true,.05)
        pred = [len(points) if k==label else 0 for k in range(1,5)]
        yield dict(seq=seq["id"],method=name,real=len(true),count=len(points),
                   count_error=error(pred,counts),matched=len(current),
                   gained=len(current.keys()-original.keys()),lost=len(original.keys()-current.keys()),
                   extra=len(points)-len(current),missing=len(true)-len(current))


if __name__=="__main__":
    groups = defaultdict(list)
    for seq in read(DATA/"sequences.json")["sequences"]:
        for row in evaluate(seq):
            groups[row["method"]].append(row)
        print(seq["folder"],flush=True)
    with (OUT/"asociacion_rf.csv").open("w",encoding="utf-8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=row,lineterminator="\n")
        writer.writeheader()
        for name,g in groups.items():
            writer.writerows(g)
            print(name,[r["count"] for r in g],sum(r["count_error"] for r in g)*25,
                  [sum(r[k] for r in g) for k in ("matched","gained","lost","extra","missing")])
