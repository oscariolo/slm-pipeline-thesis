"""Figuras de la sección 4.5.1: incidentes detectados y falsas alarmas acumulados a lo largo del flujo, una figura por
método de caché (estilo de uso_slm_flujo: eje x en lotes procesados, un panel por modelo, leyenda debajo).

  sim_flujo_lote    caché por lote, umbrales 0.90 a 0.995;
  sim_flujo_evento  caché por evento, exacta y umbrales 0.995 a 0.85;
  sim_flujo_rapida  vía rápida, exacta, 0.995 y 0.99.

Filas: incidentes detectados acumulados (de 216) y falsas alarmas acumuladas; columnas: modelo base y ajustado. Una
línea por umbral (color de claro a oscuro según el umbral) y el SLM solo como referencia punteada negra.

Lee growth.csv (ventanas de 200 lotes, generado por simulation/analyze_experiment.py) y comprueba que los totales
acumulados coinciden con summary.csv. Solo se usan las ejecuciones en modo de velocidad máxima (se excluyen las
__paced20 del modo de ritmo fijo, que growth.csv también incluye).

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/sim_flujo_metodo.py [../Tesis/scripts]
"""
import csv
from collections import defaultdict

import matplotlib

from _estilo import SCRIPTS, plt, save, setup

REPORT = SCRIPTS / "analysis/experiments/qwen35_stream_qwen3emb06b_batchinj/report"
MODELS = [("qwen35", "Modelo base"), ("qwen35_logft", "Modelo ajustado")]
METHODS = [  # (prefijo en growth.csv, nombre del archivo, título, umbrales de mayor a menor uso del SLM, mapa de color)
    ("batch", "sim_flujo_lote", "Caché por lote", ["0.995", "0.99", "0.98", "0.97", "0.95", "0.9"], "Blues"),
    ("event", "sim_flujo_evento", "Caché por evento",
     ["exact", "0.995", "0.99", "0.98", "0.97", "0.95", "0.9", "0.85"], "Greens"),
    ("fastpath", "sim_flujo_rapida", "Vía rápida", ["exact", "0.995", "0.99"], "Oranges"),
]
LABEL = {"exact": "exacta", "0.9": "0.90"}


def load():
    """{(modelo, config): [(lotes procesados, detectados acumulados, falsas alarmas acumuladas)]}."""
    with open(REPORT / "summary.csv", encoding="utf-8") as f:
        throughput_runs = {(r["model"], r["run"]) for r in csv.DictReader(f) if r["mode"] == "throughput"}
    windows = defaultdict(list)
    with open(REPORT / "growth.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["model"], r["run"]) not in throughput_runs:  # excluye las ejecuciones a ritmo fijo (__paced20)
                continue
            windows[(r["model"], r["config"])].append(
                (int(r["first_batch"]) + int(r["batches"]), int(r["detected"]), int(r["false_alarms"])))
    series = {}
    for key, rows in windows.items():
        rows.sort()
        det = fa = 0
        pts = [(0, 0, 0)]
        for end, d, a in rows:
            det, fa = det + d, fa + a
            pts.append((end, det, fa))
        series[key] = pts
    with open(REPORT / "summary.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["mode"] != "throughput":
                continue
            end, det, fa = series[(r["model"], r["config"])][-1]
            assert (det, fa, end) == (int(r["detected"]), int(r["fp"]), int(r["batches"])), (r["model"], r["config"])
    return series


def main():
    setup()
    series = load()
    for prefix, name, title, thresholds, cmap in METHODS:
        colors = matplotlib.colormaps[cmap]([0.4 + 0.55 * i / max(len(thresholds) - 1, 1)
                                             for i in range(len(thresholds))])
        fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.6), sharex=True)
        for col, (model, mtitle) in enumerate(MODELS):
            for row, idx in enumerate((1, 2)):
                ax = axes[row][col]
                ref = series[(model, "slm")]
                ax.plot([p[0] for p in ref], [p[idx] for p in ref], ":", color="black", lw=1.4, label="SLM solo",
                        zorder=4)
                for t, color in zip(thresholds, colors):
                    pts = series[(model, f"{prefix}:{t}")]
                    ax.plot([p[0] for p in pts], [p[idx] for p in pts], "-", color=color, lw=1.2, marker="o", ms=2,
                            label=LABEL.get(t, t), zorder=3)
                ax.grid(alpha=0.3, lw=0.5)
                if row == 0:
                    ax.set_title(mtitle)
                    ax.set_ylim(0, 222)
                else:
                    ax.set_xlabel("Lotes procesados")
                    ax.set_ylim(bottom=0)
        axes[0][0].set_ylabel("Incidentes detectados\nacumulados (de 216)")
        axes[1][0].set_ylabel("Falsas alarmas\nacumuladas")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, -0.01),
                   title=f"{title}, umbral:", title_fontsize=7.5, columnspacing=1.2, handlelength=1.8)
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        save(fig, name, svg=True)
        plt.close(fig)
        for model, _ in MODELS:
            ends = {t: series[(model, f"{prefix}:{t}")][-1][1:] for t in thresholds}
            print(name, model, "SLM solo", series[(model, "slm")][-1][1:], ends)


if __name__ == "__main__":
    main()
