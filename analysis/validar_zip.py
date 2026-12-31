"""Prueba independiente de los dos comandos del ZIP, sin caché ni etiquetas."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    out = ROOT / ".artifacts" / ("validacion_zip_" + args.device)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as directory:
        tmp = Path(directory)
        with ZipFile(ROOT / "entrega/parte2/team_g3.zip") as archive:
            archive.extractall(tmp)
        (tmp / "sitecustomize.py").write_text("""
import socket
import atexit
import sys
def memory():
    torch = sys.modules.get('torch')
    if torch and torch.cuda.is_initialized():
        torch.cuda.synchronize()
        print('CUDA bytes reservados (pico)', torch.cuda.max_memory_reserved(), flush=True)
atexit.register(memory)
def blocked(*args, **kwargs):
    raise RuntimeError('Red bloqueada')
socket.socket.connect = socket.socket.connect_ex = socket.socket.sendto = socket.getaddrinfo = blocked
""")
        env = dict(os.environ, PYTHONPATH=str(tmp), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        def run(task, source, *extra):
            target = tmp / (task + ".json")
            cmd = [sys.executable, "main.py", task, "--input", str(source),
                   "--output", str(target), "--device", args.device, *extra]
            start = time.perf_counter()
            subprocess.run(cmd, cwd=tmp / "team_g3", env=env, check=True)
            print(task, time.perf_counter()-start, "s", flush=True)
            shutil.copyfile(target, out / target.name)
            return json.loads(target.read_text())

        first = tmp / "first"
        (first / "images").mkdir(parents=True)
        for file in ("images.json", "images/img_000001.jpg"):
            shutil.copyfile(ROOT / "fruits_part1/train" / file, first / file)
        masks = run("detect", first, "--image-ids", "1")
        assert 0 < len(masks) <= 300 and all(
            m["image_id"] == 1 and m["category_id"] in range(1,5)
            and m["segmentation"]["size"] == [960,1280] and 0 <= m["score"] <= 1 for m in masks)
        print(len(masks), "detecciones", flush=True)
        data = ROOT / "fruits_part2/train"
        public = tmp / "public"
        public.mkdir()
        shutil.copy(data / "sequences.json", public)
        for seq in json.loads((data / "sequences.json").read_text())["sequences"]:
            folder = data / seq["folder"]
            dst = public / folder.name
            dst.mkdir()
            shutil.copy(folder / "cameras.json", dst)
            for image in (folder / "images").glob("*.jpg"):
                (dst / "images").mkdir(exist_ok=True)
                shutil.copyfile(image, dst / "images" / image.name)
        print("count desde imagenes", flush=True)
        rows = run("count", public)
        expected = json.loads((ROOT / "analysis/resultados_parte2/conteo_hibrido.json").read_text())
        print("Coincidencia exacta", rows == expected, flush=True)
        if rows != expected:
            raise ValueError(f"Revisar {out / 'count.json'}")


if __name__ == "__main__":
    main()
