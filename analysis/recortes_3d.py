"""Recortes de confirmación por reproyección de candidatos del híbrido."""
import json
from time import perf_counter

from piloto_escalas import (ROOT, DATA, TEAM, torch, np, mask, Image, load_model,
                            convert_detections, rerank, suppress_soft_fragments)
from hibrido_rf import CACHE, Cameras, combine, evidence, read

WORK = ROOT/".artifacts/recortes_3d"
PRED = ROOT/".artifacts/g3_p2/pred"


def plan(seq):
    sid = seq["id"]
    cam = Cameras(read(DATA/seq["folder"]/"cameras.json"))
    with np.load(CACHE/f"{sid}.npz") as f:
        data = dict(f)
    methods = dict(combine(cam,data))
    points = methods["union_100"]
    n,q,seen = evidence(cam,points,data,return_frames=True)
    keep = (np.arange(len(n))<len(methods["acuerdo_100"]))|((n>=6)&(q>=3))
    np.testing.assert_allclose(points[keep],methods["calidad3_100"])
    weak = []
    for frame in range(len(cam.t)):
        preds = read(PRED/f"{seq['folder']}_{frame:03}.json")["predictions"]
        seg = [p["segmentation"] for p in preds if .05<=p["score"]<.30]
        boxes = np.asarray(mask.toBbox(seg)).reshape(-1,4)
        weak.append(boxes[:,:2]+boxes[:,2:]/2)
    tasks = []
    for k in np.flatnonzero(~keep):
        candidates = []
        for f in np.flatnonzero(~seen[k]):
            p,z = cam.project(points,int(f))
            u,v = p[k]
            if z[k]<=0 or not (8<=u<1272 and 8<=v<952):
                continue
            if np.linalg.norm(p[keep]-p[k],axis=1).min()<10:
                continue
            delta = np.abs(np.flatnonzero(seen[k])-f)
            gap = int(np.minimum(delta,120-delta).min())
            distance = np.linalg.norm(weak[f]-p[k],axis=1).min(initial=999)
            priority = 3*max(0,1-distance/12)+1/gap
            l = int(np.clip(round(u)-128,0,1024))
            t = int(np.clip(round(v)-96,0,768))
            candidates.append((priority,int(f),[l,t,l+256,t+192],p[k].tolist()))
        chosen = []
        for _,f,box,uv in sorted(candidates,reverse=True):
            if all(min(abs(f-j),120-abs(f-j))>=2 for j in chosen):
                chosen.append(f)
                tasks.append(dict(seq=sid,k=int(k),frame=f,window=box,uv=uv,views=int(n[k]),
                                  quality=float(q[k]),label=int(data["label"])))
            if len(chosen)==4:
                break
    return tasks


def main():
    WORK.mkdir(exist_ok=True,parents=True)
    tasks = []
    for seq in read(DATA/"sequences.json")["sequences"]:
        group = plan(seq)
        print(seq["id"],len(group),flush=True)
        tasks.extend(group)
    manifest = WORK/"plan.json"
    if manifest.exists():
        assert read(manifest)==tasks
    else:
        manifest.write_text(json.dumps(tasks))
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = load_model(TEAM/"weights/detector.pth",768,"cpu")
    cal = read(TEAM/"weights/calibrador.json")
    with torch.inference_mode():
        for i,task in enumerate(tasks):
            path = WORK/f"{i:04}.json"
            if path.exists():
                continue
            t = perf_counter()
            sid,f,win = task["seq"],task["frame"],tuple(task["window"])
            with Image.open(DATA/f"seq_{sid:02}/images/frame_{f:03}.jpg") as im:
                crop = im.convert("RGB").crop(win)
            det = model.predict(crop,threshold=.01,include_source_image=False,antialias=True)
            raw = convert_detections(det,f+1,win,1280,960,with_provenance=True)
            preds = rerank(suppress_soft_fragments(raw,border_weight=.8,consensus=False),cal)
            result = dict(seconds=perf_counter()-t,predictions=preds)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False))
            tmp.replace(path)
            if i%20==0:
                print(i,sid,round(result["seconds"],2),flush=True)


if __name__=="__main__":
    main()
