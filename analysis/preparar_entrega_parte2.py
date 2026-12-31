"""Añade count a una copia de la entrega RF-DETR de la parte 1."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "entrega/parte2/team_g3.zip"
    output.parent.mkdir(exist_ok=True)
    with ZipFile(ROOT / "entrega/team_g3.zip") as original, ZipFile(
        output, "w", ZIP_DEFLATED
    ) as target:
        for name in original.namelist():
            data = original.read(name)
            if name == "team_g3/main.py":
                marker = b"    args = parser.parse_args()"
                if data.count(marker) != 1:
                    raise ValueError("Interfaz de la parte 1 desconocida")
                data = data.replace(marker, b"""    from src.counting.cli import add_count, run_count
    add_count(tasks)
    args = parser.parse_args()
    if args.task == 'count':
        return run_count(args)""")
            elif name == "team_g3/requirements.txt":
                data += b"\nopencv-python-headless==5.1.0.95\n"
            elif name == "team_g3/README.md":
                data += b"\n\n" + (ROOT / "analysis/resultados_parte2/integracion.md").read_bytes()
            target.writestr(name, data)
        for file in sorted((ROOT / "src/counting").glob("*.py")):
            target.write(file, "team_g3/src/counting/" + file.name)
    print(output)


if __name__ == "__main__":
    main()
