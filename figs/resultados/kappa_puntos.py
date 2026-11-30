"""Figura de la sección 4.3: kappa de Cohen de cada modelo con N = 30 y N = 20 frente a sus propias respuestas con N = 50,
como gráfico de puntos sobre líneas (estilo de la diapositiva 10 del taller de figuras: escala distinta de 0, valores
rotulados a la derecha, sin ejes superfluos). Reemplaza en el texto a kappa_consistencia y consistencia_n30_n20.

Lee chance.csv de analysis/significance/self_consistency__n30 y __n20. Un renglón por modelo, ordenado por el kappa con
N = 30; marcador hueco: el acuerdo no superó al azar (permutación con desplazamiento circular, Holm). Los IC del 95 %
están en las tablas 4.3 y 4.4.

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/kappa_puntos.py [../Tesis/scripts]
"""
import csv

from _estilo import GREY, MODEL_NAMES, OI, SCRIPTS, plt, save, setup

SIG = SCRIPTS / "analysis/significance"
SIZES = [(30, OI[0], "o", 7.0), (20, OI[1], "s", 4.0)]  # círculo grande detrás, cuadrado pequeño encima
XMIN, XMAX = -0.1, 1.0


def load(n):
    with open(SIG / f"self_consistency__n{n}" / "chance.csv", encoding="utf-8") as f:
        rows = {MODEL_NAMES[r["model"]]: (float(r["kappa"]), r["significant"] == "True") for r in csv.DictReader(f)}
    assert len(rows) == 8
    return rows


def main():
    setup()
    data = {n: load(n) for n, *_ in SIZES}
    order = sorted(data[30], key=lambda m: data[30][m][0])  # de abajo hacia arriba
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    for i, m in enumerate(order):
        ax.plot([XMIN, XMAX], [i, i], color="0.75", lw=0.6, zorder=1)
        for z, (n, color, marker, ms) in enumerate(SIZES):
            k, sig = data[n][m]
            ax.plot(k, i, marker, color=color, ms=ms, mfc=color if sig else "white", mew=1.1, zorder=3 + z)
        for j, (n, color, *_) in enumerate(SIZES):  # valores a la derecha, una columna por tamaño
            ax.text(XMAX + 0.14 + 0.14 * j, i, f"{data[n][m][0]:.2f}".replace("-", "−"), color=color,
                    fontsize=7.5, va="center", ha="right")
    top = len(order) - 1
    for j, (n, color, *_) in enumerate(SIZES):
        ax.text(XMAX + 0.14 + 0.14 * j, top + 0.8, f"$N = {n}$", color=color, fontsize=7.5, va="center", ha="right")
    ax.axvline(0, color=GREY, ls=":", lw=0.8, zorder=0)
    ax.text(0.01, -0.85, "azar", color=GREY, fontsize=7, va="center", ha="left")
    ax.set_yticks(range(len(order)), order)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(XMIN, XMAX + 0.3)
    ax.set_ylim(-1.1, top + 1.1)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_bounds(XMIN, XMAX)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Kappa de Cohen frente a la respuesta del mismo modelo con $N = 50$")
    fig.tight_layout()
    save(fig, "kappa_puntos", svg=True)
    for m in reversed(order):
        print(f"{m:28s} n30 {data[30][m][0]:.3f} sig={data[30][m][1]}  n20 {data[20][m][0]:.3f} sig={data[20][m][1]}")


if __name__ == "__main__":
    main()
