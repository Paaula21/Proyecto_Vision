"""Contrasta la salida de Colab con el conteo CPU y las etiquetas locales."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def counts(rows):
    values = {}
    for row in rows:
        key = row["sequence_id"], row["category_id"]
        n = row["count"]
        if key in values or type(n) is not int or n < 0:
            raise ValueError(f"Recuento inválido para {key}")
        values[key] = n
    return values


def verify(folder):
    data = ROOT / "fruits_part2/train"
    truth = counts(read(data / "counts.json")["counts"])
    cpu = counts(read(ROOT / "analysis/resultados_parte2/conteo_hibrido.json"))
    gpu = counts(read(folder / "count.json"))
    report = read(folder / "informe.json")
    if not (len(truth) == 16 and truth.keys() == cpu.keys() == gpu.keys()):
        raise ValueError("Se requieren las 16 combinaciones de árbol y especie")
    with (folder / "fotogramas.csv").open(encoding="utf-8-sig", newline="") as stream:
        frames = list(csv.DictReader(stream))
    expected = set()
    errors = []
    for seq in read(data / "sequences.json")["sequences"]:
        name = seq["folder"]
        expected.update((name, v["file_name"]) for v in read(data/name/"cameras.json")["frames"])
        keys = [k for k in truth if k[0] == seq["id"]]
        error = sum(abs(gpu[k]-truth[k]) for k in keys)/sum(truth[k] for k in keys)
        errors.append(error)
        print(name, sum(gpu[k] for k in keys), f"{error:.4%}")
    if len(frames) != 480 or {(r["seq"], r["image"]) for r in frames} != expected:
        raise ValueError("Los fotogramas no coinciden con las cámaras")
    if abs(report["error_pct"]-100*mean(errors)) > 1e-8 or report["coincidencia_exacta"] != (cpu == gpu):
        raise ValueError("El informe y los recuentos no concuerdan")
    print(f"Error {mean(errors):.8%}, coincidencia con CPU {cpu == gpu}")
    print(f"Detector {sum(float(r['seconds']) for r in frames):.2f} s")
    print(f"Extremo a extremo {report['total_s']/len(frames):.3f} s/imagen")
    print(f"Pico reservado {report['pico_reservado_GiB']:.3f} GiB")
    for k in sorted(cpu):
        if cpu[k] != gpu[k]:
            print(k, "CPU", cpu[k], "GPU", gpu[k], "real", truth[k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Carpeta de resultados generada por Colab")
    verify(parser.parse_args().folder)
