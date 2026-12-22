"""Figura de la sección 4.1: curvas ROC de los ocho SLM con N = 50 (OE3; informe de revisión).

Misma construcción que pr_n50.py: lee eval_invalid_as_wrong/eval_report.json de cada modelo (lotes
fallidos contados como fallos, igual que la tabla tab:res_n50), un panel por modelo en el orden del
MCC de la tabla, la curva del modelo en color y las de los otros siete en gris. El título de cada
panel lleva su AUC y su MCC; la diagonal discontinua es el clasificador al azar (AUC 0.5).

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/roc_n50.py [../Tesis/scripts]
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

    fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.5), sharex=True, sharey=True)
    for ax, (name, rep) in zip(axes.flat, rows):
        for other, orep in rows:
            if other != name:
                ax.plot(orep["roc_curve"]["fpr"], orep["roc_curve"]["tpr"], color=CONTEXT, lw=0.6, zorder=1)
        ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=0.7, zorder=2)
        roc = rep["roc_curve"]
        ax.plot(roc["fpr"], roc["tpr"], color=ACCENT, lw=1.5, zorder=3)
        ax.set_title(f"{name}\nAUC {rep['roc_auc']:.3f} · MCC {rep['matthews_corrcoef']:.3f}",
                     fontsize=7.5, loc="left", pad=3, linespacing=1.25)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.set_xticks([0, 1], ["0", "1"])
        ax.set_yticks([0, 1], ["0", "1"])
        ax.tick_params(labelsize=7, length=2.5)
    axes[0, 0].annotate("al azar", (0.62, 0.62), xytext=(2, -2), textcoords="offset points", ha="left",
                        va="top", fontsize=6.5, color=GREY)
    fig.supxlabel("Tasa de falsos positivos", fontsize=8.5, y=0.01)
    fig.supylabel("Recall", fontsize=8.5, x=0.01)
    fig.tight_layout(pad=0.4, h_pad=0.9, w_pad=0.6)
    save(fig, "roc_n50")


if __name__ == "__main__":
    main()
