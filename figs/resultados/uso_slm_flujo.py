"""Figura de la sección 4.5.3: uso del SLM a lo largo del flujo.

Lee growth.csv (generado por simulation/analyze_experiment.py) y grafica, por ventanas de
200 lotes, el porcentaje de lotes enviados al SLM frente a los lotes procesados, con un
panel por modelo (base y ajustado).

Mensaje: la caché por evento con similitud baja pronto a menos del 15 % y se mantiene, mientras que
la caché por lote y la caché por evento exacta oscilan entre el 30 % y el 70 %. Etiquetas directas al
final de cada línea, en el color de su curva un tono más oscuro (sin leyenda); ejes marcados solo en sus extremos; colores Okabe-Ito validados con el validador del skill dataviz.

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/uso_slm_flujo.py [../Tesis/scripts]
"""
import csv
from collections import defaultdict

from _estilo import GREY, SCRIPTS, plt, range_frame, save, setup

GROWTH = SCRIPTS / "analysis/experiments/qwen35_stream_qwen3emb06b_batchinj/report/growth.csv"
SERIES = [  # (config en growth.csv, etiqueta, color, grosor)
    ("batch:0.99", "Caché por lote 0.99", "#0072B2", 1.3),
    ("event:exact", "Caché por evento exacta", "#CC79A7", 1.3),
    ("fastpath:0.99", "Vía rápida 0.99", "#D55E00", 1.3),
    ("event:0.97", "Caché por evento 0.97", "#009E73", 1.6),
    ("event:0.85", "Caché por evento 0.85", "#E69F00", 1.6),
]
MODELS = [("qwen35", "Modelo base"), ("qwen35_logft", "Modelo ajustado")]


def load(path):
    data = defaultdict(list)  # (model, config) -> [(lotes procesados, % al SLM)]
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            end = int(row["first_batch"]) + int(row["batches"])
            data[(row["model"], row["config"])].append((end, 100 * float(row["slm_share"])))
    for key in data:
        data[key].sort()
    return data


def darker(color, k=0.66):
    """Mismo tono que la línea, un poco más oscuro, para el texto de su etiqueta."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#{:02x}{:02x}{:02x}".format(*(round(c * k) for c in (r, g, b)))


def spread(ys, gap):
    """Separa verticalmente las etiquetas para que no se superpongan (mantiene el orden)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def main():
    setup()
    data = load(GROWTH)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.08})
    for ax, (model, title) in zip(axes, MODELS):
        slm = data[(model, "slm")]
        ax.plot([p[0] for p in slm], [p[1] for p in slm], color=GREY, lw=1, ls=":")
        ends = []
        for config, label, color, lw in SERIES:
            pts = data.get((model, config))
            if not pts:
                raise SystemExit(f"Falta {model} / {config} en {GROWTH}")
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, lw=lw, solid_joinstyle="round")
            ends.append((xs[-1], ys[-1], label, color))
        ax.set_title(title, fontsize=8.5, loc="left", pad=4)
        ax.set_xlim(0, 4600)
        ax.set_ylim(0, 104)
        range_frame(ax, "x", [p[0] for p in slm], "{:,.0f}")  # ejes solo con los extremos
        ax.set_xticks(ax.get_xticks(), [t.get_text().replace(",", " ") for t in ax.get_xticklabels()])
        ax.set_yticks([0, 100], ["0", "100"])
        ax.tick_params(labelsize=7.5, length=2.5)
    ax.text(4600, 100, "SLM sin caché", fontsize=7, color=darker(GREY), ha="left", va="center", clip_on=False,
            transform=ax.transData)
    labels_y = spread([e[1] for e in ends], gap=7.5)
    for (x, y, label, color), ly in zip(ends, labels_y):
        ax.annotate(label, (x, y), xytext=(4680, ly), fontsize=7, color=darker(color), va="center", ha="left",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=color, lw=1.0, shrinkA=0, shrinkB=0))
    axes[0].set_ylabel("Lotes enviados al SLM (%)", fontsize=8)
    fig.supxlabel("Lotes procesados (ventanas de 200)", fontsize=8, y=0.035)
    fig.subplots_adjust(left=0.08, right=0.76, top=0.9, bottom=0.2)
    save(fig, "uso_slm_flujo")


if __name__ == "__main__":
    main()
