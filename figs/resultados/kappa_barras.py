"""Figura de la sección 4.3: kappa de Cohen de cada modelo con N = 30 y N = 20 frente a sus propias respuestas con N = 50,
como barras horizontales agrupadas (estilo de la diapositiva 10 del taller de figuras: escala desde 0, valor rotulado
al final de cada barra, sin ejes superfluos).

Lee chance.csv de analysis/significance/self_consistency__n30 y __n20. Un grupo por modelo, ordenado por el kappa con
N = 30; barra hueca: el acuerdo no superó al azar (permutación con desplazamiento circular, Holm). Los IC del 95 %
están en las tablas 4.3 y 4.4.

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/kappa_barras.py [../Tesis/scripts]
"""
import csv

from _estilo import MODEL_NAMES, OI, SCRIPTS, plt, save, setup

SIG = SCRIPTS / "analysis/significance"
SIZES = [(30, OI[0], 0.19), (20, OI[1], -0.19)]  # (N, color, desplazamiento vertical dentro del grupo)
H = 0.36  # alto de cada barra


def load(n):
    with open(SIG / f"self_consistency__n{n}" / "chance.csv", encoding="utf-8") as f:
        rows = {MODEL_NAMES[r["model"]]: (float(r["kappa"]), r["significant"] == "True") for r in csv.DictReader(f)}
    assert len(rows) == 8
    return rows


def main():
    setup()
    data = {n: load(n) for n, *_ in SIZES}
    order = sorted(data[30], key=lambda m: data[30][m][0])  # de abajo hacia arriba
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, m in enumerate(order):
        for n, color, dy in SIZES:
            k, sig = data[n][m]
            ax.barh(i + dy, k, height=H, color=color if sig else "white", edgecolor=color, lw=0.9)
            txt = f"{k:.2f}".replace("-", "−")
            x = max(k, 0) + 0.012
            ax.text(x, i + dy, txt + ("" if sig else "  (azar)"), color=color, fontsize=7, va="center", ha="left")
    top = len(order) - 1
    # Etiquetas directas de N junto a las barras del modelo superior
    for n, color, dy in SIZES:
        ax.text(data[n][order[-1]][0] + 0.075, top + dy, f"$N = {n}$", color=color, fontsize=7.5, va="center",
                ha="left", fontweight="bold")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(order)), order)
    ax.set_xticks([])  # sin escala: cada barra lleva su valor
    ax.set_xlim(-0.06, 1.0)
    ax.set_ylim(-0.6, top + 0.6)
    for side in ("left", "top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Kappa de Cohen frente a la respuesta del mismo modelo con $N = 50$")
    fig.tight_layout()
    save(fig, "kappa_barras", svg=True)
    for m in reversed(order):
        print(f"{m:28s} n30 {data[30][m][0]:.3f} sig={data[30][m][1]}  n20 {data[20][m][0]:.3f} sig={data[20][m][1]}")


if __name__ == "__main__":
    main()
