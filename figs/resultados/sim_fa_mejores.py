"""Figura de la sección 4.5.1: falsas alarmas acumuladas a lo largo del flujo con cada método de caché en su mejor
configuración, en el estilo de uso_slm_flujo (un panel por modelo, eje x en lotes procesados, leyenda debajo).

Mejor configuración de cada método: la de mayor MCC en el flujo completo (tablas 4.5 y 4.6) y, en caso de empate, la de
menor uso del SLM. Resulta la misma para ambos modelos: caché por lote 0.99, caché por evento 0.85 y vía rápida exacta.
El script lo comprueba con summary.csv. Los datos por ventana salen de growth.csv (solo ejecuciones a velocidad máxima),
mediante load() de sim_flujo_metodo.py.

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/sim_fa_mejores.py [../Tesis/scripts]
"""
import csv

from _estilo import APPROACH, plt, range_frame, save, setup
from sim_flujo_metodo import REPORT, load

MODELS = [("qwen35", "Modelo base"), ("qwen35_logft", "Modelo ajustado")]
BEST = [("batch", "0.99", "Caché por lote 0.99"), ("event", "0.85", "Caché por evento 0.85"),
        ("fastpath", "exact", "Vía rápida exacta")]


def check_best():
    """Comprueba que BEST es la configuración de mayor MCC (desempate: menor uso del SLM) de cada método y modelo."""
    with open(REPORT / "summary.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "throughput"]
    for model, _ in MODELS:
        for method, thr, _ in BEST:
            sel = [r for r in rows if r["model"] == model and r["approach"] == method]
            best = max(sel, key=lambda r: (round(float(r["mcc"]), 2), -float(r["slm_share"])))
            assert best["config"] == f"{method}:{thr}", (model, method, best["config"])
            print(model, best["config"], "MCC", round(float(best["mcc"]), 2), "FA", best["fp"],
                  "uso", round(100 * float(best["slm_share"]), 1))


def main():
    setup()
    check_best()
    series = load()
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9))
    for ax, (model, title) in zip(axes, MODELS):
        ref = series[(model, "slm")]
        label, color, _ = APPROACH["slm"]
        ax.plot([p[0] for p in ref], [p[2] for p in ref], ":", color=color, lw=1.4, label=label, zorder=4)
        ys, xs = [p[2] for p in ref], [p[0] for p in ref]
        for method, thr, label in BEST:  # solo la línea; el color identifica el método
            color = APPROACH[method][1]
            pts = series[(model, f"{method}:{thr}")]
            ax.plot([p[0] for p in pts], [p[2] for p in pts], "-", color=color, lw=1.5, label=label, zorder=3)
            ys += [p[2] for p in pts]
            xs += [p[0] for p in pts]
        ax.set_title(title)
        ax.set_xlabel("Lotes procesados")
        ax.set_ylim(bottom=0)
        range_frame(ax, "y", ys, "{:.0f}")  # ejes solo con el mínimo y el máximo
        range_frame(ax, "x", xs, "{:,.0f}")
        ax.set_xticks(ax.get_xticks(), [t.get_text().replace(",", " ") for t in ax.get_xticklabels()])
    axes[0].set_ylabel("Falsas alarmas acumuladas")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "sim_fa_mejores", svg=True)
    for model, _ in MODELS:
        print(model, "SLM solo", series[(model, "slm")][-1][2],
              {label: series[(model, f"{m}:{t}")][-1][2] for m, t, label in BEST})


if __name__ == "__main__":
    main()
