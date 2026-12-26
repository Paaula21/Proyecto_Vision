"""Cobertura y clasificación de RF-DETR con las reglas de Parte 2."""
import csv
from collections import Counter, defaultdict

import numpy as np
from pycocotools import mask

from conteo_parte2 import DATA, ROOT, OUT, read, vote
from cobertura_parte2 import matches

CACHE = ROOT/".artifacts/g3_p2/pred"


def evaluate(seq):
    folder = DATA/seq["folder"]
    truth = defaultdict(list)
    for a in read(folder/"annotations.json")["annotations"]:
        if a["area"]>=20:
            truth[a["image_id"]-1].append(a)
    fruits = read(folder/"fruits.json")["fruits"]
    ids = {f["fruit_id"] for f in fruits}
    species, = {f["category_id"] for f in fruits}
    hits = defaultdict(Counter)
    labels = defaultdict(Counter)
    correct = defaultdict(set)
    totals = Counter()
    frames = []
    times = []
    for n in range(seq["frames"]):
        row = read(CACHE/f"{folder.name}_{n:03}.json")
        times.append(row["seconds"])
        pred = row["predictions"]
        assert all(p["image_id"]==n+1 for p in pred)
        frames.append([dict(label=p["category_id"],score=p["score"]) for p in pred if p["score"]>=.3])
        gt = truth[n]
        scores = np.array([p["score"] for p in pred])
        iou = np.asarray(mask.iou([p["segmentation"] for p in pred],
                                   [a["segmentation"] for a in gt],[0]*len(gt))).reshape(len(pred),len(gt))
        for score in (.05,.3,.7):
            totals[score] += int((scores>=score).sum())
            for minimum in (.5,.3):
                key = score,minimum
                for i,j in matches(iou,scores,*key):
                    fid = gt[j]["fruit_id"]
                    label = pred[i]["category_id"]
                    hits[key][fid] += 1
                    labels[key][label] += 1
                    if label==species:
                        correct[key].add(fid)
    winner,margin = vote(frames)
    for score in (.05,.3,.7):
        for minimum in (.5,.3):
            key = score,minimum
            cnt = hits[key]
            hist = Counter(min(3,cnt[f]) for f in ids)
            yield dict(seq=folder.name,score=score,iou=minimum,total=len(ids),seen=len(cnt),
                       zero=hist[0],one=hist[1],two=hist[2],three_plus=hist[3],
                       seen_correct=len(correct[key]),predictions=totals[score],pairs=sum(cnt.values()),
                       orange=labels[key][1],apple=labels[key][2],pear=labels[key][3],lemon=labels[key][4],
                       actual=species,vote=winner,margin=round(margin,5),seconds=round(sum(times),3))


if __name__=="__main__":
    rows = []
    for seq in read(DATA/"sequences.json")["sequences"]:
        rows.extend(evaluate(seq))
        print(rows[-4])
    with (OUT/"cobertura_g3.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
