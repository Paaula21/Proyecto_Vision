"""Prueba mínimos adaptados sobre secuencias submuestreadas, solo en análisis."""
import csv
from statistics import mean

import numpy as np

from muestreo_hibrido import ROOT, OUT, read, observations
from src.counting import geometry as g


def candidates(cam, frames):
    tracks = g.track_2d(frames, return_indices=True)
    epi, n, *_ = g.reconstruct_direct(cam, frames)
    for minimum, direct in ((6, 7), (4, 5), (3, 4)):
        audit = {}
        xyz = g.reconstruct(cam, frames, tracks, min_views=minimum, radius=.1, joint=True, audit=audit)
        if len(xyz):
            groups = [np.array(audit["support"][i]) for i in audit["keep"]]
            xyz = g.explore(cam, xyz, groups, audit)
        model = g.Association(cam, frames, xyz)
        a = xyz
        if len(xyz):
            centers, groups = model.merge(.6, return_groups=True)
            recovered = model.recover(return_ids=True, include_near=True)
            a = g.multiview(centers, g.apply(model, centers, groups, recovered, .6))
        b = epi[n >= direct]
        pairs = g.match(a, b, .1)
        ib = np.array(list(pairs), dtype=int)
        ia = np.array([pairs[j][0] for j in ib], dtype=int)
        points = np.vstack(((a[ia]+b[ib])/2, np.delete(a, ia, axis=0), np.delete(b, ib, axis=0)))
        evidence = dict(uv=model.uv, times=model.t, tol=model.tol, score=model.score)
        support, quality = g.evidence(cam, points, evidence)
        common = np.arange(len(points)) < len(ia)
        for q in (3, 2, 1.5):
            yield minimum, direct, q, points[common | ((support >= minimum) & (quality >= q))]


def main():
    data = ROOT / "fruits_part2/train"
    with (OUT/"muestreo_hibrido.csv").open() as f:
        baseline = {(int(r["seq"]), int(r["step"]), int(r["offset"])):int(r["count"])
                    for r in csv.DictReader(f)}
    rows = []
    for seq in read(data/"sequences.json")["sequences"]:
        folder = data/seq["folder"]
        camera = read(folder/"cameras.json")
        frames = [observations(read(ROOT/".artifacts/g3_p2/pred"/
                  f"{folder.name}_{v['frame']:03d}.json")["predictions"]) for v in camera["frames"]]
        fruits = read(folder/"fruits.json")["fruits"]
        true = np.array([f["center"] for f in fruits])
        for step in (2,3):
            for start in range(step):
                cam = g.Cameras(dict(camera, frames=camera["frames"][start::step]))
                subset = frames[start::step]
                assert all(g.vote(subset)[0] == f["category_id"] for f in fruits)
                for m,d,q,points in candidates(cam, subset):
                    if m == 6 and q == 3:
                        assert len(points) == baseline[seq["id"],step,start]
                    rows.append(dict(seq=seq["id"],step=step,offset=start,views=m,direct=d,q=q,
                        count=len(points),error=abs(len(points)-len(true))/len(true),
                        pairs=len(g.match(points,true,.05))))
            print(seq["id"],step,flush=True)
    with (OUT/"muestreo_adaptado.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for step in (2,3):
        for m in (6,4,3):
            for q in (3,2,1.5):
                group = [r for r in rows if (r["step"],r["views"],r["q"]) == (step,m,q)]
                print(step,m,q,mean(r["error"] for r in group),sum(r["pairs"] for r in group)/step)


if __name__ == "__main__":
    main()
