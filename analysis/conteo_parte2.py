"""Referencias de conteo sobre la caché de inferencia de la Parte 2."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".artifacts/cobertura_p2"
DATA = ROOT / "fruits_part2/train"
OUT = ROOT / "analysis/resultados_parte2"
SCORE = 0.30


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_frames(seq):
    frames = []
    for n in range(seq["frames"]):
        row = read(CACHE / f"{seq['folder']}_{n:03}.json")
        frames.append([d for d in row["detections"] if d["score"] >= SCORE])
    return frames


def vote(frames):
    for threshold in (0.7, SCORE):
        votes = []
        for frame in frames:
            weights = np.zeros(4)
            for d in frame:
                if d["score"] >= threshold:
                    weights[d["label"]-1] += d["score"]
            if weights.sum():
                votes.append(weights / weights.sum())
        if votes:
            mean = np.mean(votes, axis=0)
            return int(mean.argmax()+1), float(mean.max()-np.sort(mean)[-2])
    return None, 0.0


def geometry(frame):
    boxes = np.array([d["box"] for d in frame]).reshape(-1, 4)
    sizes = boxes[:, 2:] - boxes[:, :2]
    return boxes[:, :2] + sizes/2, np.sqrt(sizes.prod(axis=1))


def forecast(track, n):
    last, center, diameter = track[-1]
    if len(track) > 1:
        prev, origin, _ = track[-2]
        center = center + (center-origin) * ((n-last)/(last-prev))
    return center, diameter


def track_2d(frames, *, return_indices=False, min_length=3):
    tracks = []
    active = []
    indices = {}
    for n, frame in enumerate(frames):
        active = [t for t in active if n-t[-1][0] <= 3]
        centers, diameters = geometry(frame)
        used = set()
        if active and frame:
            predicted, sizes = zip(*(forecast(t, n) for t in active))
            dist = np.linalg.norm(np.asarray(predicted)[:, None] - centers, axis=2)
            cost = 2*dist / np.maximum(np.asarray(sizes)[:, None]+diameters, 1e-9)
            missing = np.full((len(active), len(active)), 1.5)
            rows, cols = linear_sum_assignment(np.hstack((cost, missing)))
            for i, j in zip(rows, cols):
                if j < len(frame) and cost[i,j] < 1.5:
                    active[i].append((n, centers[j], diameters[j]))
                    if return_indices:
                        indices[id(active[i])].append((n, int(j)))
                    used.add(j)
        for j in range(len(frame)):
            if j not in used:
                track = [(n, centers[j], diameters[j])]
                active.append(track)
                tracks.append(track)
                if return_indices:
                    indices[id(track)] = [(n, j)]
    if return_indices:
        return [indices[id(t)] for t in tracks if len(t) >= min_length]
    return [t for t in tracks if len(t) >= min_length]


def error(pred, truth):
    return sum(abs(a-b) for a,b in zip(pred, truth, strict=True)) / sum(truth)


def main():
    sequences = read(DATA/"sequences.json")["sequences"]
    truth = read(DATA/"counts.json")["counts"]
    outputs = {"maximo": [], "seguimiento2d": []}
    results = []
    for seq in sequences:
        sid = seq["id"]
        frames = load_frames(seq)
        label, margin = vote(frames)
        sizes = list(map(len, frames))
        start = perf_counter()
        tracks = track_2d(frames)
        elapsed = perf_counter()-start
        actual = [next(c["count"] for c in truth if c["sequence_id"] == sid
                       and c["category_id"] == k) for k in range(1,5)]
        row = dict(seq=sid, real=sum(actual), label=label, margin=round(margin,4),
                   detections=sum(sizes), peak_frame=int(np.argmax(sizes)),
                   first=sum(t[0][0]==0 for t in tracks),
                   last=sum(t[-1][0]==len(frames)-1 for t in tracks),
                   tracking_s=round(elapsed,3))
        for method, count in zip(outputs, (max(sizes),len(tracks))):
            pred = [count if k==label else 0 for k in range(1,5)]
            outputs[method].extend(dict(sequence_id=sid,category_id=k,count=v)
                                   for k,v in enumerate(pred,1))
            row[method] = count
            row[method+"_error"] = error(pred,actual)
        results.append(row)
        print(row)
    for name in outputs:
        print(name, np.mean([r[name+"_error"] for r in results]))
    OUT.mkdir(exist_ok=True)
    for name, data in {**outputs, "comparativa2d":results}.items():
        (OUT/f"{name}.json").write_text(json.dumps(data,indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
