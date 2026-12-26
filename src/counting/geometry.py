from collections import defaultdict
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

SCORE = .30
MIN_SIN = np.sin(np.deg2rad(5))
GAPS = (4,8,12,18,24,32,40,50)


def vote(frames):
    for threshold in (0.7, SCORE):
        votes = []
        for frame in frames:
            weights = np.zeros(4)
            for d in frame:
                if d["score"] >= threshold:
                    weights[d["label"]-1] += d["score"]
            if weights.sum():
                votes.append(weights / weights.sum())
        if votes:
            mean = np.mean(votes, axis=0)
            return int(mean.argmax()+1), float(mean.max()-np.sort(mean)[-2])
    return None, 0.0


def geometry(frame):
    boxes = np.array([d["box"] for d in frame]).reshape(-1, 4)
    sizes = boxes[:, 2:] - boxes[:, :2]
    return boxes[:, :2] + sizes/2, np.sqrt(sizes.prod(axis=1))


def forecast(track, n):
    last, center, diameter = track[-1]
    if len(track) > 1:
        prev, origin, _ = track[-2]
        center = center + (center-origin) * ((n-last)/(last-prev))
    return center, diameter


def track_2d(frames, *, return_indices=False, min_length=3):
    tracks = []
    active = []
    indices = {}
    for n, frame in enumerate(frames):
        active = [t for t in active if n-t[-1][0] <= 3]
        centers, diameters = geometry(frame)
        used = set()
        if active and frame:
            predicted, sizes = zip(*(forecast(t, n) for t in active))
            dist = np.linalg.norm(np.asarray(predicted)[:, None] - centers, axis=2)
            cost = 2*dist / np.maximum(np.asarray(sizes)[:, None]+diameters, 1e-9)
            missing = np.full((len(active), len(active)), 1.5)
            rows, cols = linear_sum_assignment(np.hstack((cost, missing)))
            for i, j in zip(rows, cols):
                if j < len(frame) and cost[i,j] < 1.5:
                    active[i].append((n, centers[j], diameters[j]))
                    if return_indices:
                        indices[id(active[i])].append((n, int(j)))
                    used.add(j)
        for j in range(len(frame)):
            if j not in used:
                track = [(n, centers[j], diameters[j])]
                active.append(track)
                tracks.append(track)
                if return_indices:
                    indices[id(track)] = [(n, j)]
    if return_indices:
        return [indices[id(t)] for t in tracks if len(t) >= min_length]
    return [t for t in tracks if len(t) >= min_length]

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


def multiview(centers, decisions):
    active = np.ones(len(centers), bool)
    points = centers.copy()
    added = []
    for action, indices, y, n, med, score, angle in decisions:
        if action in ("sustitucion", "fusion"):
            points[indices[0]] = y
            if action == "fusion":
                active[indices[1]] = False
        elif action == "nuevo" and med <= .5 and angle >= 30 and n >= 8 and score >= .5:
            added.append(y)
    return np.vstack((points[active], np.array(added).reshape(-1, 3)))


def hybrid(cam, frames):
    """Combina trayectorias refinadas y triangulación epipolar independiente."""
    if sum(bool(f) for f in frames) < 6:
        return None, 0
    audit = {}
    tracks = track_2d(frames, return_indices=True)
    xyz = reconstruct(cam, frames, tracks, min_views=6, radius=.100, joint=True, audit=audit)
    if len(xyz):
        groups = [np.array(audit["support"][i]) for i in audit["keep"]]
        xyz = explore(cam, xyz, groups, audit)
    model = Association(cam, frames, xyz)
    a = xyz
    if len(xyz):
        centers, groups = model.merge(.6, return_groups=True)
        recovered = model.recover(return_ids=True, include_near=True)
        a = multiview(centers, apply(model, centers, groups, recovered, .6))

    epi, views, *_ = reconstruct_direct(cam, frames)
    b = epi[views >= 7]
    pairs = match(a, b, .100)
    ib = np.array(list(pairs), dtype=int)
    ia = np.array([pairs[j][0] for j in ib], dtype=int)
    common = (a[ia] + b[ib]) / 2
    points = np.vstack((common, np.delete(a, ia, axis=0), np.delete(b, ib, axis=0)))
    both = np.arange(len(points)) < len(common)
    data = dict(uv=model.uv, times=model.t, tol=model.tol, score=model.score)
    support, quality = evidence(cam, points, data)
    return vote(frames)[0], int(np.count_nonzero(both | ((support >= 6) & (quality >= 3))))
