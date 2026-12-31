"""Prueba reglas geométricas globales para los candidatos exclusivos."""
from collections import defaultdict
from statistics import mean

import numpy as np
from scipy.spatial.distance import cdist

from posicion_consenso import CACHE, DATA, Cameras, evidence, match, read, variants, write


def filters(cam, data, points, common, support, quality):
    _, _, seen = evidence(cam, points, data, return_frames=True)
    protected = np.arange(len(points)) < common
    base = (support >= 6) & (quality >= 3)
    angle = np.zeros(len(points))
    for k in np.flatnonzero(~protected):
        frames = np.flatnonzero(seen[k])
        if len(frames) < 2:
            continue
        rays = points[k] - cam.t[frames]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        angle[k] = np.degrees(np.arccos(np.clip(np.abs(rays @ rays.T).min(), 0, 1)))
    distances = cdist(points, points)
    np.fill_diagonal(distances, np.inf)
    nearest = distances[:, protected | base].min(axis=1)
    yield "base", protected | base
    for degree in (15, 30):
        wide = angle >= degree
        yield f"angulo{degree}", protected | (base & wide)
        yield f"rescate{degree}", protected | base | (
            wide & (support >= 6) & (quality >= 2) & (nearest >= .10))
        yield f"equilibrio{degree}", protected | ((support >= 6) & wide & (
            (quality >= 3) | ((quality >= 2) & (nearest >= .10))))
    for distance in (.05, .075):
        yield f"distancia{distance}", protected | (base & (nearest >= distance))


def main():
    groups = defaultdict(list)
    for seq in read(DATA/"sequences.json")["sequences"]:
        sid = seq["id"]
        folder = DATA/seq["folder"]
        cam = Cameras(read(folder/"cameras.json"))
        with np.load(CACHE/f"{sid}.npz") as f:
            data = dict(f)
        fruits = read(folder/"fruits.json")["fruits"]
        true = np.array([f["center"] for f in fruits])
        assert all(f["category_id"] == data["label"] for f in fruits)
        for name, points, keep, support, quality, _, common in variants(cam, data, .1):
            if name not in ("media", "mejor", "epipolar"):
                continue
            for rule, mask in filters(cam, data, points, common, support, quality):
                if rule == "base":
                    assert np.array_equal(mask, keep)
                method = name + "_" + rule
                paired = set(match(points[mask], true, .05))
                if method == "media_base":
                    original = paired
                count = int(mask.sum())
                groups[method].append(dict(method=method, seq=sid, count=count,
                    error=abs(count-len(true))/len(true), matches=len(paired), extra=count-len(paired),
                    gained=len(paired-original), lost=len(original-paired)))
    write("filtro_consenso.csv", [row for rows in groups.values() for row in rows])
    def rank(method, ids):
        rows = [groups[method][i] for i in ids]
        return mean(r["error"] for r in rows), -sum(r["matches"] for r in rows)
    for k in sorted(groups, key=lambda m: rank(m, range(4))):
        print(k, [r["count"] for r in groups[k]], rank(k, range(4)))
    chosen = [min(groups, key=lambda k: rank(k, set(range(4))-{i})) for i in range(4)]
    print(chosen, mean(groups[k][i]["error"] for i,k in enumerate(chosen)))


if __name__ == "__main__":
    main()
