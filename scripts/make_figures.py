"""
Genera las figuras del README a partir de results/benchmark_results.csv.

    python scripts/make_figures.py

No requiere COLMAP ni HLoc: trabaja sobre los resultados ya medidos.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "benchmark_results.csv"
FIGS = ROOT / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

C_COLMAP, C_HLOC = "#1f6f8b", "#c2643a"
plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "-",
    "figure.dpi": 160,
})

df = pd.read_csv(CSV)
df["short"] = df["dataset"].str.replace("_sub30", "", regex=False)
df["reg_pct"] = 100 * df["registered_images"] / df["total_images"]

# ---------------------------------------------------------------- figura 1
# Lo que realmente decide si una reconstruccion existe: cuantas camaras
# consigue registrar cada metodo.
colmap = df[df.method == "COLMAP"]
order = (colmap.sort_values(["scene_type", "registered_images"], ascending=[False, True])
         ["short"].tolist())
piv = df.pivot(index="short", columns="method", values="registered_images").loc[order]
n_int = (colmap.scene_type == "Interior").sum()   # el grupo interior va abajo

fig, ax = plt.subplots(figsize=(7.6, 4.6))
y = np.arange(len(piv))
h = 0.38
ax.barh(y + h / 2, piv["HLoc"], h, label="HLoc (SuperPoint + SuperGlue)", color=C_HLOC)
ax.barh(y - h / 2, piv["COLMAP"], h, label="COLMAP (SIFT)", color=C_COLMAP)
ax.axvline(30, color="#555", lw=1, ls="--")
ax.text(30.4, -0.9, "30 imágenes\npor escena", fontsize=7.5, color="#555", va="bottom")
# separador entre escenas interiores y exteriores
ax.axhline(n_int - 0.5, color="#bbb", lw=0.9)
ax.text(33.4, n_int / 2 - 0.5, "I N T E R I O R", fontsize=7.5, color="#888",
        rotation=270, va="center", ha="center")
ax.text(33.4, (n_int + len(piv)) / 2 - 0.5, "E X T E R I O R", fontsize=7.5, color="#888",
        rotation=270, va="center", ha="center")
ax.set_yticks(y, piv.index, fontsize=8)
ax.set_xlabel("Imágenes registradas")
ax.set_title("Robustez del registro por escena", fontweight="bold", loc="left", pad=22)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left",
          bbox_to_anchor=(0, 1.005), handlelength=1.2)
ax.set_xlim(0, 34.5)
ax.set_ylim(-1, len(piv) - 0.3)
fig.tight_layout()
fig.savefig(FIGS / "registered_images.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- figura 2
# El intercambio: robustez a cambio de precision y tiempo.
agg = df.groupby(["scene_type", "method"]).agg(
    puntos=("points_3d", "mean"),
    error=("reproj_error_px", "mean"),
    tiempo=("time_s", "mean"),
).reset_index()

fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.4))
titulos = [
    ("puntos", "Puntos 3D (media)", "más es mejor"),
    ("error", "Error de reproyección (px)", "menos es mejor"),
    ("tiempo", "Tiempo por escena (s)", "menos es mejor"),
]
for ax, (col, titulo, nota) in zip(axes, titulos):
    for i, tipo in enumerate(["Exterior", "Interior"]):
        sub = agg[agg.scene_type == tipo].set_index("method")
        ax.bar(i - 0.19, sub.loc["COLMAP", col], 0.36, color=C_COLMAP)
        ax.bar(i + 0.19, sub.loc["HLoc", col], 0.36, color=C_HLOC)
    ax.set_xticks([0, 1], ["Exterior", "Interior"], fontsize=8)
    ax.set_title(f"{titulo}\n", fontsize=9, fontweight="bold", loc="left", pad=6)
    ax.text(0, 1.01, nota, transform=ax.transAxes, fontsize=7,
            color="#666", ha="left", va="bottom")
fig.legend(handles=[
    plt.Rectangle((0, 0), 1, 1, color=C_COLMAP, label="COLMAP (SIFT)"),
    plt.Rectangle((0, 0), 1, 1, color=C_HLOC, label="HLoc (SuperPoint + SuperGlue)"),
], frameon=False, fontsize=8, ncol=2, loc="lower center",
    bbox_to_anchor=(0.5, -0.03), handlelength=1.2)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(FIGS / "tradeoff.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- resumen
tot = df.groupby("method").agg(reg=("registered_images", "sum"),
                               tot=("total_images", "sum"))
for m, r in tot.iterrows():
    print(f"{m:8s} {r.reg:>4}/{r.tot} imágenes registradas "
          f"({100 * r.reg / r.tot:.1f} %)")
print(f"figuras en {FIGS}")
