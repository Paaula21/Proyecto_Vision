"""Mide la cobertura ideal del muestreo usando solo etiquetas de entrenamiento."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "fruits_part2" / "train"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    counts = read(ROOT / "counts.json")["counts"]
    for seq in read(ROOT / "sequences.json")["sequences"]:
        folder = ROOT / seq["folder"]
        frames = [set() for _ in range(seq["frames"])]
        for camera in read(folder / "cameras.json")["frames"]:
            assert (folder / "images" / camera["file_name"]).is_file()
        for ann in read(folder / "annotations.json")["annotations"]:
            if ann["area"] >= 20:
                frames[ann["image_id"] - 1].add(ann["fruit_id"])
        ids = set.union(*frames)
        fruits = read(folder / "fruits.json")["fruits"]
        assert ids == {f["fruit_id"] for f in fruits}
        assert len(ids) == sum(c["count"] for c in counts if c["sequence_id"] == seq["id"])
        visibility = [sum(f["fruit_id"] in frame for frame in frames) for f in fruits]
        assert visibility == [f["frames_visible"] for f in fruits]
        print(folder.name, "total", len(ids), "máximo", max(map(len, frames)),
              "extremos", len(frames[0] & frames[-1]),
              "una vista", visibility.count(1), "dos vistas", visibility.count(2))
        for step in (2, 3, 4):
            missed = [len(ids - set.union(*frames[offset::step])) for offset in range(step)]
            print("  paso", step, "ausentes por desfase", missed)


if __name__ == "__main__":
    main()
