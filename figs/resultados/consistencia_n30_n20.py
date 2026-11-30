"""Figura de la sección 4.3: consistencia de cada modelo con N = 30 y N = 20 frente a sus propias respuestas con N = 50.

Lee chance.csv de analysis/significance/self_consistency__n30 y __n20 (kappa, alertas repetidas y coincidentes,
cada una con su IC del 95 %, y la prueba contra el azar con Holm). Tres paneles con eje y compartido:
kappa de Cohen, proporción de alertas repetidas y proporción de alertas coincidentes. Marcador hueco (solo en el
panel del kappa): el acuerdo no superó al azar. No compara desempeño entre tamaños de lote: cada lote pequeño se compara con la respuesta del
mismo modelo al lote de 50 más parecido.

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/consistencia_n30_n20.py [../Tesis/scripts]
"""
import csv

from _estilo import GREY, MODEL_NAMES, OI, SCRIPTS, plt, save, setup

SIG = SCRIPTS / "analysis/significance"
SIZES = [(30, OI[0], "o", 0.17), (20, OI[1], "s", -0.17)]  # (N, color, marcador, desplazamiento vertical)
PANELS = [("kappa", "Kappa de Cohen", (-0.12, 1.0)),
          ("repeated", "Alertas repetidas", (-0.04, 1.0)),
          ("matching", "Alertas coincidentes", (-0.04, 1.0))]


def load(n):
    with open(SIG / f"self_consistency__n{n}" / "chance.csv", encoding="utf-8") as f:
        rows = {MODEL_NAMES[r["model"]]: r for r in csv.DictReader(f)}
    assert len(rows) == 8
    return rows


def main():
    setup()
    data = {n: load(n) for n, *_ in SIZES}
    order = sorted(data[30], key=lambda m: float(data[30][m]["kappa"]))  # de abajo hacia arriba
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.3), sharey=True, gridspec_kw={"width_ratios": [1.25, 1, 1]})
    for ax, (key, title, xlim) in zip(axes, PANELS):
        for n, color, marker, dy in SIZES:
            for i, m in enumerate(order):
                r = data[n][m]
                v, lo, hi = float(r[key]), float(r[f"{key}_ci_low"]), float(r[f"{key}_ci_high"])
                sig = r["significant"] == "True" or key != "kappa"  # la prueba contra el azar es del kappa
                ax.errorbar(v, i + dy, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt=marker, color=color, ms=4.2,
                            lw=1.0, mfc=color if sig else "white", mew=1.0, zorder=3)
        if key == "kappa":
            ax.axvline(0, color=GREY, ls="--", lw=0.8)
            ax.text(0, len(order) - 0.45, " azar", color=GREY, fontsize=7, va="center")
        ax.set_xlim(*xlim)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.25, lw=0.5)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(order) - 0.2)
    axes[0].set_yticks(range(len(order)), order)
    # Etiquetas directas de N junto al modelo superior del primer panel
    top = order[-1]
    for n, color, marker, dy in SIZES:
        axes[0].text(float(data[n][top]["kappa_ci_low"]) - 0.03, len(order) - 1 + dy, f"$N = {n}$",
                     color=color, fontsize=7.5, ha="right", va="center")
    fig.tight_layout(w_pad=0.8, rect=(0, 0.05, 1, 1))
    fig.text(0.62, 0.012, "Acuerdo con la respuesta del mismo modelo con $N = 50$ (barras: IC 95 %)",
             ha="center", fontsize=8.5)
    save(fig, "consistencia_n30_n20", svg=True)
    for m in reversed(order):
        print(f"{m:28s}", "   ".join(
            f"n{n} " + " ".join(f"{k[:3]} {float(data[n][m][k]):.2f}" for k, *_ in PANELS) + f" sig={data[n][m]['significant']}"
            for n, *_ in SIZES))


if __name__ == "__main__":
    main()
