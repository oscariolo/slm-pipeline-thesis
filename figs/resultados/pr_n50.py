"""Figura de la sección 4.1: curvas de precisión-recall de los ocho SLM con N = 50.

Lee eval_invalid_as_wrong/eval_report.json de cada modelo (lotes fallidos contados como fallos, igual
que la tabla tab:res_n50). Un panel por modelo, en el orden del MCC de la tabla: la curva del modelo
en color y las de los otros siete en gris, para comparar sin leyenda. El título de cada panel lleva
su AP y su MCC; la línea discontinua es el clasificador al azar (0.029).

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/pr_n50.py [../Tesis/scripts]
"""
import json

from _estilo import GREY, MODEL_NAMES, OI, SCRIPTS, plt, save, setup

N50 = SCRIPTS / "analysis/batch_size_matrix/n50"
ACCENT, CONTEXT = OI[0], "#d4d4d4"


def main():
    setup()
    rows = []
    for folder, name in MODEL_NAMES.items():
        rep = json.loads((N50 / folder / "eval_invalid_as_wrong" / "eval_report.json").read_text())
        assert rep["total_samples"] == 4463, (name, rep["total_samples"])
        rows.append((name, rep))
    rows.sort(key=lambda r: -r[1]["matthews_corrcoef"])  # mismo orden que la tabla
    base = 130 / 4463

    fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.5), sharex=True, sharey=True)
    for ax, (name, rep) in zip(axes.flat, rows):
        for other, orep in rows:
            if other != name:
                ax.plot(orep["pr_curve"]["recall"], orep["pr_curve"]["precision"], color=CONTEXT, lw=0.6,
                        drawstyle="steps-post", zorder=1)
        ax.axhline(base, color=GREY, ls="--", lw=0.7, zorder=2)
        pr = rep["pr_curve"]
        ax.plot(pr["recall"], pr["precision"], color=ACCENT, lw=1.5, drawstyle="steps-post", zorder=3)
        ax.set_title(f"{name}\nAP {rep['average_precision']:.3f} · MCC {rep['matthews_corrcoef']:.3f}",
                     fontsize=7.5, loc="left", pad=3, linespacing=1.25)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.set_xticks([0, 1], ["0", "1"])
        ax.set_yticks([0, 1], ["0", "1"])
        ax.tick_params(labelsize=7, length=2.5)
    axes[0, 0].annotate("al azar", (0.55, base), xytext=(0, 1.5), textcoords="offset points", ha="center",
                        va="bottom", fontsize=6.5, color=GREY)
    fig.supxlabel("Recall", fontsize=8.5, y=0.01)
    fig.supylabel("Precisión", fontsize=8.5, x=0.01)
    fig.tight_layout(pad=0.4, h_pad=0.9, w_pad=0.6)
    save(fig, "pr_n50")


if __name__ == "__main__":
    main()
