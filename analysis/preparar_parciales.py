"""Prepara una copia del entrenamiento RF-DETR con las ventanas de la prueba de parciales."""
import csv
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "analysis/resultados_parte2/recortes_entrenamiento.csv"
    with source.open() as file:
        indices = {int(r["image_id"]): int(r["window"]) for r in csv.DictReader(file)
                   if r["method"] == "equilibrada"}
    if len(indices) != 200 or not all(0 <= k < 9 for k in indices.values()):
        raise ValueError("Se necesita una ventana de la cuadrícula por imagen")
    with ZipFile(ROOT / "entrega/team_g3.zip") as original:
        member = "team_g3/entrenamiento/datos.py"
        code = original.read(member).decode("utf-8")
        marker = 'list(grid_windows(image["width"], image["height"]))[index % 9]'
        if code.count(marker) != 1:
            raise ValueError("Comprobar el selector de ventanas del ZIP de origen")
        code = code.replace(marker, marker.split("[index")[0] + '[PARTIAL_WINDOWS[image["id"]]]')
        code += f"\n\nPARTIAL_WINDOWS = {indices!r}\n"
        compile(code, member, "exec")
        out = ROOT / ".artifacts/entrenamiento_parciales"
        for name in original.namelist():
            if name.startswith(("team_g3/entrenamiento/", "team_g3/src/")) and name.endswith(".py"):
                dst = out / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                payload = code.encode() if name == member else original.read(name)
                compile(payload, name, "exec")
                dst.write_bytes(payload)
        print(out / "team_g3")


if __name__ == "__main__":
    main()
