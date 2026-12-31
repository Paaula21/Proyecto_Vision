"""Audita la pérdida de identidades y compara posiciones sin usar etiquetas para decidir."""
import csv
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from hibrido_rf import DATA, OUT, CACHE, Cameras, evidence, match, read


def write(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def variants(cam, data, radius):
    a, b = data["a"], data["b"]
    pairs = match(a, b, radius)
    ib = np.array(list(pairs), dtype=int)
    ia = np.array([pairs[j][0] for j in ib], dtype=int)
    left, right = a[ia], b[ib]
    ua, ub = np.delete(np.arange(len(a)), ia), np.delete(np.arange(len(b)), ib)
    mapping = [np.argsort(np.r_[ia, ua]), np.argsort(np.r_[ib, ub])]
    mapping[1][ub] += len(ua)
    midpoint = (left + right) / 2
    # Comparar alternativas completas con la misma competencia por observaciones.
    def score(p):
        return evidence(cam, np.vstack((p, a[ua], b[ub])), data)[1][:len(ia)]
    q = np.stack([score(p) for p in (midpoint, left, right)])
    best = np.stack((midpoint, left, right))[q.argmax(axis=0), np.arange(len(ia))]
    endpoint = np.where((q[1] > q[2])[:, None], left, right)
    for name, pos in (("media", midpoint), ("extremo", endpoint), ("mejor", best),
                      ("trayectoria", left), ("epipolar", right)):
        points = np.vstack((pos, a[ua], b[ub]))
        support, quality = evidence(cam, points, data)
        keep = (np.arange(len(points)) < len(ia)) | ((support >= 6) & (quality >= 3))
        yield name, points, keep, support, quality, mapping, len(ia)


def main():
    losses, results = [], []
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
        previous = [match(data[k], true, .05) for k in ("a", "b")]
        union = set(previous[0]) | set(previous[1])
        for radius in (100, 75, 50):
            for name, points, keep, support, quality, mapping, common in variants(cam, data, radius/1000):
                method = f"{name}_{radius}"
                paired = match(points[keep], true, .05)
                if method == "media_100":
                    base = set(paired)
                    assert len(points[keep]) == [194,187,194,164][sid-1]
                    for j in sorted(union - base):
                        idx = sorted({int(mapping[k][m[j][0]]) for k,m in enumerate(previous) if j in m})
                        i = min(idx, key=lambda x: np.linalg.norm(points[x]-true[j]))
                        dist = np.linalg.norm(points[i]-true[j])
                        if np.any(np.linalg.norm(points[keep]-true[j], axis=1) <= .05):
                            cause = "competencia"
                        elif i < common:
                            cause = "promedio"
                        else:
                            cause = "vistas" if support[i] < 6 else "calidad"
                        losses.append(dict(seq=sid, fruit_id=fruits[j]["fruit_id"], cause=cause,
                                           a=int(j in previous[0]), b=int(j in previous[1]),
                                           mm=round(dist*1000,2), views=support[i], quality=round(quality[i],3)))
                n = int(keep.sum())
                row = dict(method=method, seq=sid, count=n, error=abs(n-len(true))/len(true),
                           matches=len(paired), extra=n-len(paired), gained=len(set(paired)-base),
                           lost=len(base-set(paired)), median_mm=np.median([d*1000 for _,d in paired.values()]))
                results.append(row)
                groups[method].append(row)
    assert len(losses) == 16
    write("perdidas_consenso.csv", losses)
    write("posicion_consenso.csv", results)
    print(Counter(r["cause"] for r in losses))
    def rank(method, indices):
        rows = [groups[method][i] for i in indices]
        return mean(r["error"] for r in rows), -sum(r["matches"] for r in rows)
    for name, rows in groups.items():
        print(name, [r["count"] for r in rows], rank(name, range(4)))
    chosen = [min(groups, key=lambda k: rank(k, set(range(4))-{i})) for i in range(4)]
    print(chosen, mean(groups[k][i]["error"] for i,k in enumerate(chosen)))


if __name__ == "__main__":
    main()
