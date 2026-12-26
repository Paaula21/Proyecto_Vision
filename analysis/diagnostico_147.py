"""Diagnóstico por fruta. Las identidades reales se usan solo como control."""
import csv
from collections import Counter, defaultdict

import numpy as np
from pycocotools import mask
from scipy.optimize import least_squares, linear_sum_assignment

from centros_rf import estimate
from cobertura_parte2 import matches
from triangulacion_parte2 import (CACHE, DATA, OUT, SCORE, Cameras, pairs, read,
                                  reconstruct, solve, track_2d)


def prepare(seq):
    truth = defaultdict(list)
    for a in read(DATA/seq["folder"]/"annotations.json")["annotations"]:
        if a["area"]>=20:
            truth[a["image_id"]-1].append(a)
    frames, labels = [], []
    weak, relaxed = Counter(), Counter()
    for n in range(seq["frames"]):
        preds = [p for p in read(CACHE/f"{seq['folder']}_{n:03}.json")["predictions"]
                 if p["score"]>=.05]
        scores = np.array([p["score"] for p in preds])
        gt = truth[n]
        iou = np.asarray(mask.iou([p["segmentation"] for p in preds],
                                  [a["segmentation"] for a in gt],[0]*len(gt))).reshape(len(preds),len(gt))
        for threshold,minimum,counter in [(.05,.5,weak),(SCORE,.3,relaxed)]:
            for _,j in matches(iou,scores,threshold,minimum):
                counter[gt[j]["fruit_id"]] += 1
        ids = {i:gt[j]["fruit_id"] for i,j in matches(iou,scores,SCORE,.5)}
        frame = []
        for i in np.flatnonzero(scores>=SCORE):
            uv,half,_ = estimate(preds[i]["segmentation"])
            frame.append(dict(box=np.r_[uv[2]-half,uv[2]+half]))
            labels.append(ids.get(i,-1))
        frames.append(frame)
    return frames,np.array(labels),weak,relaxed


def oracle(cam, audit, ids, point):
    """Ajuste con identidad conocida y centros de círculo predichos."""
    f = audit["times"][ids]
    uv = audit["uv"][ids]
    if len(f)<3:
        return None
    d = cam.rays(uv,f)
    if not len(pairs(d)):
        return None
    start = solve(cam.t[f],d)
    def residual(x):
        return ((cam.project(x,f)[0]-uv)/audit["tol"][ids,None]).ravel()
    x = least_squares(residual,start,loss="soft_l1",max_nfev=30).x
    if np.any(cam.project(x,f)[1]<=0):
        return None
    return float(np.linalg.norm(x-point)*1000)


def diagnose(seq):
    folder = DATA/seq["folder"]
    cam = Cameras(read(folder/"cameras.json"))
    frames,labels,weak,relaxed = prepare(seq)
    tracks = track_2d(frames,return_indices=True)
    audit = {}
    xyz = reconstruct(cam,frames,tracks,min_views=6,joint=True,radius=.100,audit=audit)
    fruits = read(folder/"fruits.json")["fruits"]
    true = np.array([f["center"] for f in fruits])
    dist = np.linalg.norm(xyz[:,None]-true,axis=2)
    def paired(radius):
        i,j = linear_sum_assignment(np.where(dist<=radius,dist,1000.))
        return set(j[dist[i,j]<=radius])
    found = paired(.05)
    assert (len(xyz),len(found))==[(185,160),(187,164),(179,155),(159,118)][seq["id"]-1]
    print(folder.name,"pairs 3/5/7.5/10cm", [len(paired(r)) for r in (.03,.05,.075,.1)],flush=True)
    offsets = np.cumsum([0]+list(map(len,frames)))
    longest = Counter()
    for track in tracks:
        counts = Counter(labels[offsets[n]+j] for n,j in track)
        longest |= counts
    # Vincular centros finales a una identidad solo con mayoría estricta de apoyos.
    dominant = defaultdict(list)
    for k,i in enumerate(audit["keep"]):
        support = audit["support"][i]
        fid,votes = Counter(labels[support]).most_common(1)[0]
        if fid!=-1 and votes>len(support)/2:
            dominant[fid].append((k,np.array(support)[labels[support]==fid]))
    for j,f in enumerate(fruits):
        if j in found:
            continue
        point = true[j]
        fid = f["fruit_id"]
        ids = np.flatnonzero(labels==fid)
        proj,_ = cam.project(point,audit["times"][ids])
        consistent = int(np.sum(np.linalg.norm(proj-audit["uv"][ids],axis=1)<audit["tol"][ids]))
        near = {name:np.linalg.norm(audit[name]-point,axis=1) for name in ("seeds","refined","fused")}
        support_max = max((len(audit["support"][i]) for i in np.flatnonzero(near["fused"]<=.05)),default=0)
        if dist[:,j].min()<=.05:
            stage = "competencia_final"
        elif near["fused"].min()<=.05:
            stage = "soporte_final" if support_max<6 else "angulo_final"
        elif near["refined"].min()<=.05:
            stage = "fusion"
        elif near["seeds"].min()<=.05:
            stage = "seleccion_refinado"
        elif longest[fid]<3:
            stage = "sin_tramo"
        else:
            stage = "sin_semilla_cercana"
        reason = "sin_mascara" if not len(ids) else "pocas_vistas" if len(ids)<6 else stage
        depth = None
        if dominant[fid]:
            k,s = min(dominant[fid],key=lambda item:dist[item[0],j])
            rays = point-cam.t[audit["times"][s]]
            rays /= np.linalg.norm(rays,axis=1,keepdims=True)
            depth = float(np.median(np.abs(rays@(xyz[k]-point)))/dist[k,j])
        yield dict(seq=seq["id"],fruit_id=fid,cause=reason,stage=stage,
                   visible=f["frames_visible"],hits=len(ids),hits_score005=weak[fid],
                   hits_iou03=relaxed[fid],consistent=consistent,longest=longest[fid],
                   seed_mm=near["seeds"].min()*1000,refined_mm=near["refined"].min()*1000,
                   fused_mm=near["fused"].min()*1000,support_max=support_max,
                   nearest_mm=dist[:,j].min()*1000,depth_fraction=depth,
                   oracle_mm=oracle(cam,audit,ids,point))


if __name__=="__main__":
    rows = []
    for seq in read(DATA/"sequences.json")["sequences"]:
        group = list(diagnose(seq))
        rows.extend(group)
        print(Counter(r["cause"] for r in group),flush=True)
    assert len(rows)==len({(r["seq"],r["fruit_id"]) for r in rows})==147
    with (OUT/"diagnostico_147.csv").open("w",newline="",encoding="utf-8") as file:
        writer = csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
