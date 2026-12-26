"""Guarda los mapas completos y su proyección máxima frontal."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from volumen_rf import DATA, OUT, WORK, Cameras, prepare, read, volume, np


def main():
    fig,axes = plt.subplots(2,4,figsize=(12,6.6),sharex=True,sharey=True,layout="constrained")
    for col,seq in enumerate(read(DATA/"sequences.json")["sequences"]):
        cam = Cameras(read(DATA/seq["folder"]/"cameras.json"))
        data = prepare(seq)
        for row,cut in enumerate((.30,.05)):
            d = {k:data[k][data["score"]>=cut] for k in ("uv","score","tol","t")}
            path = WORK/f"{seq['folder']}_{row}.npy"
            volume(cam,d,path)
            projection = np.load(path,mmap_mode="r").max(axis=1).T
            ax = axes[row,col]
            im = ax.imshow(projection,origin="lower",extent=(-2,2,0,3.6),cmap="inferno",
                           vmin=0,vmax=5,interpolation="nearest")
            if row==0:
                ax.set_title(("Limón","Manzana","Naranja","Pera")[col])
            else:
                ax.set_xlabel("x (m)")
            if col==0:
                ax.set_ylabel(("≥ 0,30","≥ 0,05")[row]+"  ·  z (m)")
    fig.suptitle("Evidencia 3D por árbol y umbral de confianza",fontsize=16)
    fig.colorbar(im,ax=axes,shrink=.8,extend="max",label="Voto suavizado máximo en el eje y")
    fig.savefig(OUT/"mapas_volumen.png",dpi=150)


if __name__=="__main__":
    main()
