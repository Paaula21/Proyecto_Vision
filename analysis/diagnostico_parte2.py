"""Diagnóstico del seguimiento con cajas reales y predicciones de Parte 1."""
import hashlib
import json
from collections import Counter

import numpy as np
from pycocotools import mask

from conteo_parte2 import CACHE, DATA, OUT, ROOT, SCORE, load_frames, read, track_2d
from cobertura_parte2 import matches, rle


def training():
    weights = ROOT / "entrega/team_3/weights"
    annotations = ROOT / "fruits_part1/train/annotations.json"
    cfg = read(weights / "config.json")
    assert hashlib.sha256(annotations.read_bytes()).hexdigest() == cfg["annotations_sha256"]
    assert hashlib.sha256((weights/"detector.pth").read_bytes()).hexdigest() == read(CACHE/"meta.json")["sha256"]
    data = read(annotations)
    assert data["categories"] == read(DATA/"sequences.json")["categories"]
    result = {}
    for key in ("train_ids","val_ids"):
        counts = Counter(a["category_id"] for a in data["annotations"] if a["image_id"] in cfg[key])
        result[key] = dict(images=len(cfg[key]), annotations=[counts[i] for i in range(1,5)])
    return result


def summarize(tracks, identities, total):
    dominant = Counter()
    mixed = unsupported = switches = 0
    touches = Counter()
    for track in tracks:
        ids = [identities[n][j] for n,j in track if identities[n][j] is not None]
        if not ids:
            unsupported += 1
            continue
        votes = Counter(ids)
        dominant[votes.most_common(1)[0][0]] += 1
        touches.update(votes.keys())
        mixed += len(votes)>1
        switches += sum(a!=b for a,b in zip(ids,ids[1:]))
    duplicates = sum(v-1 for v in dominant.values())
    assert len(tracks) == unsupported + duplicates + len(dominant)
    return dict(tracks=len(tracks), unsupported=unsupported, mixed=mixed, switches=switches,
                represented=len(dominant), missing=total-len(dominant), extra=duplicates,
                fragmented=sum(v>1 for v in touches.values()), touched=len(touches),
                max_fragments=max(touches.values(),default=0))


def oracle(ids):
    """Conserva las reglas temporales, pero enlaza por identidad real."""
    last = {}
    length = Counter()
    count = 0
    for n, frame in enumerate(ids):
        for fid in frame:
            if fid is None:
                continue
            if n-last.get(fid, -4) > 3:
                length[fid] = 0
            length[fid] += 1
            last[fid] = n
            count += length[fid] == 3
    return count


def diagnose(seq):
    folder = DATA/seq["folder"]
    frames = load_frames(seq)
    total = len(read(folder/"fruits.json")["fruits"])
    gt = [[] for _ in frames]
    for a in read(folder/"annotations.json")["annotations"]:
        if a["area"]>=20:
            x,y,w,h = a["bbox"]
            gt[a["image_id"]-1].append(dict(box=[x,y,x+w,y+h], fid=a["fruit_id"], mask=a["segmentation"]))
    gt_ids = [[a["fid"] for a in f] for f in gt]
    ideal = summarize(track_2d(gt,return_indices=True), gt_ids,total)
    ideal["oracle"] = oracle(gt_ids)
    tracks = track_2d(frames,return_indices=True)
    stats = {"gt":ideal}
    matrices = []
    for frame,anns in zip(frames,gt):
        pred = [rle(d["runs"],seq["height"],seq["width"]) for d in frame]
        matrices.append(np.asarray(mask.iou(pred,[a["mask"] for a in anns],[0]*len(anns))).reshape(len(frame),len(anns)))
    for threshold in (.5,.3):
        identities = []
        labels = Counter()
        unmatched = Counter()
        for frame,anns,iou in zip(frames,gt,matrices):
            ids = [None]*len(frame)
            for i,j in matches(iou,np.array([d["score"] for d in frame]),SCORE,threshold):
                ids[i] = anns[j]["fid"]
                labels[frame[i]["label"]] += 1
            for i,fid in enumerate(ids):
                if fid is None:
                    best = iou[i].max(initial=0)
                    unmatched["competition" if best>=threshold else "partial" if best>0 else "no_overlap"] += 1
            identities.append(ids)
        result = summarize(tracks,identities,total)
        result["oracle"] = oracle(identities)
        result.update(labels=[labels[k] for k in range(1,5)],unmatched=dict(unmatched),
                      no_overlap_tracks=sum(all(not matrices[n][j].any() for n,j in t) for t in tracks))
        assert sum(labels.values())+sum(unmatched.values()) == sum(map(len,frames))
        stats[str(threshold)] = result
    return stats


if __name__ == "__main__":
    report = {"split":training()}
    baseline = read(OUT/"comparativa2d.json")
    for seq in read(DATA/"sequences.json")["sequences"]:
        stats = diagnose(seq)
        assert stats["0.5"]["tracks"] == next(r["seguimiento2d"] for r in baseline if r["seq"]==seq["id"])
        report[seq["folder"]] = stats
    raw = Counter(d["label"] for p in CACHE.glob("seq_02_*.json") for d in read(p)["detections"])
    report["seq_02_raw_labels"] = [raw[k] for k in range(1,5)]
    (OUT/"diagnostico.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(report["split"], report["seq_02_raw_labels"])
    for k,v in report.items():
        if k.startswith("seq_") and isinstance(v,dict):
            print(k,v["gt"],v["0.5"],v["0.3"]["unsupported"])
