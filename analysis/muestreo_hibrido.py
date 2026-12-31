"""Comprueba la alternativa de ahorrar inferencia saltando imágenes con los mismos umbrales."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.counting.cli import observations, read
from src.counting.geometry import Cameras, hybrid

OUT = ROOT / "analysis/resultados_parte2"


def main():
    data = ROOT / "fruits_part2/train"
    rows = []
    for seq in read(data/"sequences.json")["sequences"]:
        folder = data/seq["folder"]
        camera = read(folder/"cameras.json")
        masks = ROOT / ".artifacts/g3_p2/pred"
        frames = []
        seconds = []
        for view in camera["frames"]:
            name = f"{folder.name}_{view['frame']:03d}.json"
            saved = read(masks/name)
            frames.append(observations(saved["predictions"]))
            seconds.append(saved["seconds"])
        for step in (1, 2, 3):
            for start in range(step):
                sampled = dict(camera, frames=camera["frames"][start::step])
                label, n = hybrid(Cameras(sampled), frames[start::step])
                truth = read(folder/"fruits.json")["fruits"]
                error = sum(abs((n if label == k else 0)-sum(f["category_id"] == k for f in truth))
                            for k in range(1,5))/len(truth)
                row = dict(seq=seq["id"], step=step, offset=start, category=label, count=n, error=error,
                           seconds_previous=sum(seconds[start::step]))
                print(row, flush=True)
                rows.append(row)
    with (OUT/"muestreo_hibrido.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for step in (1,2,3):
        part = [r for r in rows if r["step"] == step]
        print(step, np.mean([r["error"] for r in part]), sum(r["seconds_previous"] for r in part)/step)


if __name__ == "__main__":
    main()
