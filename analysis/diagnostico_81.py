"""Diagnóstico exclusivo de los fallos comunes, sin cambiar el contador."""
import csv
from collections import defaultdict

import numpy as np
from pycocotools import mask

from cobertura_parte2 import matches
from centros_rf import estimate
from diagnostico_147 import oracle
from hibrido_rf import CACHE as HYBRID
from profundidad_rf import CACHE, DATA, OUT, Cameras, match, read


def table(name):
    with (OUT/name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def evaluate(seq):
    sid = seq["id"]
    folder = DATA/seq["folder"]
    cam = Cameras(read(folder/"cameras.json"))
    fruits = read(folder/"fruits.json")["fruits"]
    xyz = np.array([f["center"] for f in fruits])
    with np.load(HYBRID/f"{sid}.npz") as f:
        data = dict(f)
    prior = {int(r["fruit_id"]):r for r in table("hibrido_frutas.csv") if int(r["seq"])==sid}
    for key,source in (("a","anterior"),("b","epipolar")):
        paired = match(data[key],xyz,.05)
        assert all(int(prior[f["fruit_id"]][source])==(j in paired) for j,f in enumerate(fruits))
    missed = {fid for fid,r in prior.items() if r["anterior"]==r["epipolar"]=="0"}
    ep = [r for r in table("epipolar_xyz.csv") if int(r["seq"])==sid]
    ep_xyz = np.array([[float(r[k]) for k in "xyz"] for r in ep])
    paired4 = match(ep_xyz,xyz,.05)
    relaxed = set(match(data["a"],xyz,.075)) | set(match(data["b"],xyz,.075))
    gt = defaultdict(list)
    areas = defaultdict(list)
    for a in read(folder/"annotations.json")["annotations"]:
        if a["area"]>=20:
            gt[a["image_id"]-1].append(a)
            areas[a["fruit_id"]].append(a["area"])
    hits = defaultdict(list)
    controls = defaultdict(list)
    for n,anns in gt.items():
        p = [d for d in read(CACHE/f"{folder.name}_{n:03}.json")["predictions"] if d["score"]>=.05]
        scores = np.array([d["score"] for d in p])
        strong = np.flatnonzero(scores>=.30)
        idx = np.flatnonzero(data["times"]==n)
        np.testing.assert_allclose(scores[strong],data["score"][idx])
        lookup = dict(zip(strong,idx))
        iou = np.asarray(mask.iou([d["segmentation"] for d in p],
            [a["segmentation"] for a in anns],[0]*len(anns))).reshape(len(p),len(anns))
        for key,score,threshold in (("base",.30,.5),("weak",.05,.5),("partial",.30,.3)):
            for i,j in matches(iou,scores,score,threshold):
                fid = anns[j]["fruit_id"]
                hits[fid,key].append(lookup.get(i,-1))
                if fid in missed and key!="base":
                    centers,half,_ = estimate(p[i]["segmentation"])
                    controls[fid,key].append((n,centers[2],max(3.,.7*np.sqrt(half.prod()))))
    for located in (False,True):
        sizes = [max(ar) for fid,ar in areas.items() if (fid not in missed)==located]
        views = [len(ar) for fid,ar in areas.items() if (fid not in missed)==located]
        print(sid,located,len(sizes),np.median(sizes),np.median(views),sum(s<100 for s in sizes))
    for j,f in enumerate(fruits):
        fid = f["fruit_id"]
        if fid not in missed:
            continue
        ids = np.array(hits[fid,"base"],dtype=int)
        assert (ids>=0).all() and len(areas[fid])==f["frames_visible"]
        frames = data["times"][ids]
        p,_ = cam.project(xyz[j],frames)
        residual = np.linalg.norm(p-data["uv"][ids],axis=1)
        good = residual<data["tol"][ids]
        fit = oracle(cam,data,ids,xyz[j])
        def control(key):
            obs = controls[fid,key]
            if len(obs)<3:
                return None
            frames,uv,tol = map(np.array,zip(*obs))
            return oracle(cam,dict(times=frames,uv=uv,tol=tol),np.arange(len(obs)),xyz[j])
        angle = None
        if len(ids)>1:
            rays = cam.rays(data["uv"][ids],frames)
            angle = np.degrees(np.arccos(np.clip(np.abs(rays@rays.T).min(),0,1)))
        if f["frames_visible"]<6:
            reason = "visibilidad"
        elif not len(ids):
            reason = "sin_pareja"
        elif len(ids)<6:
            reason = "pocas"
        elif fit is not None and fit<=50:
            reason = "asociacion"
        else:
            reason = "geometria"
        yield dict(seq=sid,fruit_id=fid,reason=reason,visible=len(areas[fid]),
                   max_area=max(areas[fid]),hits=len(ids),weak=len(hits[fid,"weak"]),
                   partial=len(hits[fid,"partial"]),consistent=int(good.sum()),
                   angle_deg=angle,median_px=np.median(residual) if len(ids) else None,
                   oracle_mm=fit,weak_mm=control("weak"),partial_mm=control("partial"),
                   previous_mm=1000*np.linalg.norm(data["a"]-xyz[j],axis=1).min(),
                   epipolar_mm=1000*np.linalg.norm(data["b"]-xyz[j],axis=1).min(),
                   matched75=int(j in relaxed),epipolar4=int(j in paired4),
                   hybrid=int(prior[fid]["hibrido"]))


if __name__=="__main__":
    rows = []
    for seq in read(DATA/"sequences.json")["sequences"]:
        group = list(evaluate(seq))
        print(seq["folder"],len(group),flush=True)
        rows.extend(group)
    assert len(rows)==len({(r["seq"],r["fruit_id"]) for r in rows})==81
    with (OUT/"diagnostico_81.csv").open("w",encoding="utf-8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
