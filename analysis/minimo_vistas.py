"""Barrido del soporte final de centros sin cambiar sus hipótesis iniciales."""
import csv
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from triangulacion_parte2 import (
    DATA, OUT, Cameras, error, observations, read, reconstruct, track_2d, vote,
)

LIMITS = range(3, 13)


def evaluate(seq, baseline):
    folder = DATA / seq["folder"]
    cam = Cameras(read(folder / "cameras.json"))
    frames = observations(seq, "rf", cam)
    label, _ = vote(frames)
    tracks = track_2d(frames, return_indices=True)
    xyz, views = reconstruct(cam, frames, tracks, return_support=True)
    fruits = read(folder / "fruits.json")["fruits"]
    true = np.array([f["center"] for f in fruits])
    counts = [sum(f["category_id"] == c for f in fruits) for c in range(1, 5)]
    distances = np.linalg.norm(xyz[:, None, :] - true, axis=2)
    for minimum in LIMITS:
        dist = distances[views >= minimum]
        i, j = linear_sum_assignment(np.where(dist <= .05, dist, 1000.))
        matched = int(np.sum(dist[i, j] <= .05))
        pred = [len(dist) if c == label else 0 for c in range(1, 5)]
        score = error(pred, counts)
        if minimum == 3:
            assert (len(dist), matched, score) == (
                baseline["count"], baseline["matched_5cm"], baseline["count_error"])
        yield dict(seq=seq["id"], minimum=minimum, real=len(true), count=len(dist),
                   count_error=score, matched_5cm=matched, extra=len(dist)-matched,
                   missing=len(true)-matched)


def main():
    baseline = {r["seq"]: r for r in read(OUT / "triangulacion_rf.json")}
    rows = [r for seq in read(DATA / "sequences.json")["sequences"]
            for r in evaluate(seq, baseline[seq["id"]])]
    with (OUT / "minimo_vistas.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for m in LIMITS:
        group = [r for r in rows if r["minimum"] == m]
        print(m, [r["count"] for r in group], round(100*mean(r["count_error"] for r in group), 4),
              [sum(r[k] for r in group) for k in ("matched_5cm", "extra", "missing")])
    held = []
    for sid in baseline:
        def score(m):
            return mean(r["count_error"] for r in rows if r["seq"] != sid and r["minimum"] == m)
        best = min(LIMITS, key=score)
        test = next(r for r in rows if r["seq"] == sid and r["minimum"] == best)
        held.append(test["count_error"])
        print("Reservado", sid, best, test["count"], test["count_error"])
    print("LOO", mean(held))


if __name__ == "__main__":
    main()
