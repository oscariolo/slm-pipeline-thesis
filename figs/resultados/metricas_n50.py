"""Figuras de la sección 4.1: precisión, F1, MCC y balanced accuracy de los ocho SLM con N = 50, con IC del 95 %
(una figura por métrica: metricas_n50_{precision,f1,mcc,balacc}.pdf/.svg).

Lee per_model.csv (valor e IC bootstrap por bloques) y pairwise.csv (permutación pareada, Holm) de
analysis/significance/ground_truth_batches_final__final_is_error__as_wrong. Un renglón por modelo ordenado por
MCC (mismo orden en las cuatro figuras) y corchete "n.s." entre Granite-4.1-3B y Phi-3.5-mini
donde ese par no fue significativo. Solo se grafican métricas en las que los modelos se distinguieron
(el recall se omite: 14 de 28 pares no significativos).

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/metricas_n50.py [../Tesis/scripts]
"""
import csv

from _estilo import GREY, MODEL_COLORS, MODEL_NAMES, SCRIPTS, plt, range_frame, save, setup

SIG = SCRIPTS / "analysis/significance/ground_truth_batches_final__final_is_error__as_wrong"
METRICS = [("precision", "Precisión", 0.029, (0.0, 0.26)),  # (clave, título, valor al azar, límites x)
           ("f1_score", "$F_1$", None, (0.0, 0.42)),
           ("matthews_corrcoef", "MCC", 0.0, (-0.03, 0.50)),
           ("balanced_accuracy", "Balanced accuracy", 0.5, (0.47, 0.97))]
SHORT = {"precision": "precision", "f1_score": "f1", "matthews_corrcoef": "mcc", "balanced_accuracy": "balacc"}
BEST = "Qwen3.5-9B"
PAIR = ("Granite-4.1-3B", "Phi-3.5-mini")


def load():
    with open(SIG / "per_model.csv", encoding="utf-8") as f:
        rows = {MODEL_NAMES[r["model"]]: r for r in csv.DictReader(f)}
    assert len(rows) == 8 and all(r["n_graded"] == "4463" for r in rows.values())
    with open(SIG / "pairwise.csv", encoding="utf-8") as f:
        pw = {(r["metric"], frozenset((MODEL_NAMES[r["model_a"]], MODEL_NAMES[r["model_b"]]))): r
              for r in csv.DictReader(f)}
    return rows, pw


def main():
    setup()
    rows, pw = load()
    order = sorted(rows, key=lambda m: float(rows[m]["matthews_corrcoef"]))  # de abajo hacia arriba
    y = {m: i for i, m in enumerate(order)}
    for key, title, chance, xlim in METRICS:  # una figura por métrica
        fig, ax = plt.subplots(figsize=(5.2, 2.5))
        ax.set_xlim(*xlim)
        if chance is not None:
            ax.axvline(chance, color=GREY, ls="--", lw=0.8)
            ax.text(chance, len(order) - 0.45, " azar", color=GREY, fontsize=7, va="center", ha="left")
        for m in order:
            r = rows[m]
            v, lo, hi = float(r[key]), float(r[f"{key}_ci_low"]), float(r[f"{key}_ci_high"])
            ax.errorbar(v, y[m], xerr=[[v - lo], [hi - v]], fmt="o", color=MODEL_COLORS[m],
                        ms=5 if m == BEST else 4, lw=1.1, capsize=0, zorder=3)
        if pw[(key, frozenset(PAIR))]["significant"] != "True":  # corchete n.s. entre Granite y Phi
            x = max(float(rows[p][f"{key}_ci_high"]) for p in PAIR)
            span = xlim[1] - xlim[0]
            xb = x + 0.03 * span
            ax.plot([xb - 0.01 * span, xb, xb, xb - 0.01 * span], [y[PAIR[0]], y[PAIR[0]], y[PAIR[1]], y[PAIR[1]]],
                    color="black", lw=0.7)
            ax.text(xb + 0.012 * span, (y[PAIR[0]] + y[PAIR[1]]) / 2, "n.s.", va="center", fontsize=7)
        ax.set_xlabel(f"{title} (barras: IC 95 %)")
        range_frame(ax, "x", [float(rows[m][key]) for m in order], "{:.3f}")  # marcas en el mínimo y el máximo
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(order) - 0.2)
        ax.set_yticks(range(len(order)), order)
        for lab in ax.get_yticklabels():
            lab.set_color(MODEL_COLORS[lab.get_text()])
            if lab.get_text() == BEST:
                lab.set_fontweight("bold")
        fig.tight_layout()
        save(fig, f"metricas_n50_{SHORT[key]}", svg=True)
        plt.close(fig)
    for m in reversed(order):
        print(f"{m:28s}", "  ".join(f"{k[:4]} {float(rows[m][k]):.3f} [{float(rows[m][k + '_ci_low']):.3f}, "
                                     f"{float(rows[m][k + '_ci_high']):.3f}]" for k, *_ in METRICS))


if __name__ == "__main__":
    main()
