"""Métricas por imagen, árbol y muestra del piloto multiescala."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask

from cobertura_parte2 import matches

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT/".artifacts/piloto_escalas"
DATA = ROOT/"fruits_part2/train"
OUT = ROOT/"analysis/resultados_parte2"
METHODS = ("3x3","4x4","5x5","dirigidos")


def read(path):
    import json
    return json.loads(path.read_text())


def evaluate(seq,hard,threshold=.30,methods=METHODS):
    truth = defaultdict(list)
    for a in read(DATA/seq/"annotations.json")["annotations"]:
        if a["area"]>=20:
            truth[a["image_id"]-1].append(a)
    for n in range(0,120,20):
        data = read(PILOT/f"{seq}_{n:03}.json")
        gt = truth[n]
        ids = {(seq,a["fruit_id"]) for a in gt}
        assert len(ids)==len(gt)
        for method in methods:
            row = data[method]
            preds = [p for p in row["predictions"] if p["score"]>=threshold]
            scores = np.array([p["score"] for p in preds])
            iou = np.asarray(mask.iou([p["segmentation"] for p in preds],
                                      [a["segmentation"] for a in gt],[0]*len(gt))).reshape(len(preds),len(gt))
            pairs = matches(iou,scores,threshold,.50)
            seen = {(seq,gt[j]["fruit_id"]) for i,j in pairs}
            best = iou.max(axis=1,initial=0)
            fp = len(preds)-len(pairs)
            duplicate = int((best>=.5).sum())-len(pairs)
            partial = int(((best>0)&(best<.5)).sum())
            background = int((best==0).sum())
            assert fp==duplicate+partial+background
            yield dict(seq=seq,frame=n,method=method,visible=len(gt),tp=len(pairs),fp=fp,
                       duplicate=duplicate,partial=partial,background=background,
                       tiny=sum(a["area"]<100 for a in gt),
                       tiny_tp=sum(gt[j]["area"]<100 for i,j in pairs),
                       small=sum(a["area"]<400 for a in gt),
                       small_tp=sum(gt[j]["area"]<400 for i,j in pairs),
                       inference=row["inference"],seconds=row["seconds"],
                       ids=ids,seen=seen,hard=ids&hard,hard_hits=seen&hard)


def summarize(rows,seq,method):
    selected = [r for r in rows if r["method"]==method]
    sums = {k:sum(r[k] for r in selected) for k in
            ("visible","tp","fp","duplicate","partial","background","tiny","tiny_tp","small","small_tp")}
    sets = {k:set.union(*(r[k] for r in selected)) for k in ("ids","seen","hard","hard_hits")}
    base = set.union(*(r["seen"] for r in rows if r["method"]=="3x3"))
    times = [r["seconds"] for r in selected]
    return dict(seq=seq,method=method,frames=len(selected),**sums,
                **{k:len(v) for k,v in sets.items()},gained=len(sets["seen"]-base),lost=len(base-sets["seen"]),
                precision=sums["tp"]/(sums["tp"]+sums["fp"]),recall=sums["tp"]/sums["visible"],
                coverage=len(sets["seen"])/len(sets["ids"]),
                mean_inference=np.mean([r["inference"] for r in selected]),
                seconds=np.mean(times),median=np.median(times),p90=np.percentile(times,90))


def main():
    with (OUT/"diagnostico_81.csv").open() as f:
        hard = {(f"seq_{int(r['seq']):02}",int(r["fruit_id"])) for r in csv.DictReader(f)}
    rows,summary = [],[]
    for seq in sorted(DATA.glob("seq_*")):
        group = list(evaluate(seq.name,hard))
        rows.extend(group)
        summary.extend(summarize(group,seq.name,m) for m in METHODS)
    for method in METHODS:
        total = summarize(rows,"total",method)
        print(total)
        summary.append(total)
    sweep = []
    for cutoff in (.32,.34,.36,.38,.40):
        trial = [r for seq in sorted(DATA.glob("seq_*"))
                 for r in evaluate(seq.name,hard,cutoff,("dirigidos",))]
        result = summarize(trial+[r for r in rows if r["method"]=="3x3"],"total","dirigidos")
        sweep.append(dict(threshold=cutoff,**result))
    for row in rows:
        for k in ("ids","seen","hard","hard_hits"):
            row[k] = " ".join(str(i) for _,i in sorted(row[k]))
    for name,table in [("escalas_imagen",rows),("escalas_resumen",summary),("escalas_umbral",sweep)]:
        with (OUT/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=table[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)


if __name__=="__main__":
    main()
