"""Figura de la sección 4.5.4: latencia mediana de detección en función del ritmo de llegada.

Recalcula el modelo de colas de simulation/analyze_experiment.py sobre las ejecuciones en modo de
velocidad máxima, con cada tiempo de proceso limitado a 30 s (sección 3.8.4: excluye la pausa de
unas tres horas del equipo del modelo base). Un panel por modelo, una línea por método; los ritmos
inestables (tiempo medio de proceso mayor que el intervalo entre lotes) se marcan con una cruz.
Mismo estilo que uso_slm_flujo.py: los mismos colores por método, etiquetas directas al final de
cada línea en el color de su curva un tono más oscuro (sin leyenda), sin cuadrícula y ejes marcados
solo en sus extremos.

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/sim_latencia.py [../Tesis/scripts]
"""
import math
import statistics
import sys

from _estilo import GREY, SCRIPTS, plt, range_frame, save, setup

sys.path.insert(0, str(SCRIPTS))
import simulation.analyze_experiment as ae  # noqa: E402

EXP = SCRIPTS / "analysis/experiments/qwen35_stream_qwen3emb06b_batchinj"
CAP_S = 30.0
RATES = [5, 10, 20, 30]
MODELS = [("qwen35", "Modelo base"), ("qwen35_logft", "Modelo ajustado")]
SERIES = [  # (carpeta de la ejecución, etiqueta, color, grosor), colores de uso_slm_flujo.py
    ("slm", "SLM sin caché", GREY, 1.1),
    ("batch_0.99", "Caché por lote 0.99", "#0072B2", 1.3),
    ("event_exact", "Caché por evento exacta", "#CC79A7", 1.3),
    ("fastpath_0.99", "Vía rápida 0.99", "#D55E00", 1.3),
    ("event_0.97", "Caché por evento 0.97", "#009E73", 1.6),
    ("event_0.85", "Caché por evento 0.85", "#E69F00", 1.6),
]


def darker(color, k=0.66):
    """Mismo tono que la línea, un poco más oscuro, para el texto de su etiqueta."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#{:02x}{:02x}{:02x}".format(*(round(c * k) for c in (r, g, b)))


def spread_log(ys, gap):
    """Separa las etiquetas en escala logarítmica (gap en décadas) sin cambiar su orden."""
    logs = [math.log10(y) for y in ys]
    order = sorted(range(len(logs)), key=lambda i: logs[i])
    for a, b in zip(order, order[1:]):
        if logs[b] - logs[a] < gap:
            logs[b] = logs[a] + gap
    return [10 ** v for v in logs]


_raw_service = ae.service_time


def capped_service(batch):
    s = _raw_service(batch)
    return None if s is None else min(s, CAP_S)


ae.service_time = capped_service  # queue_model_latencies usa esta función del módulo


def main():
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
    all_y = []
    for ax, (model, title) in zip(axes, MODELS):
        ends = []
        for run_name, label, color, lw in SERIES:
            run = ae.load_run(EXP / model / run_name)
            ys, unstable = [], []
            for rate in RATES:
                lat, _, stable = ae.queue_model_latencies(run, float(rate))
                ys.append(statistics.median(lat))
                if not stable:
                    unstable.append((rate, ys[-1]))
            ax.plot(RATES, ys, color=color, lw=lw, ls=":" if run_name == "slm" else "-", marker="o", ms=2.5,
                    zorder=3)
            if unstable:
                ax.plot(*zip(*unstable), "x", color=color, ms=6.5, mew=1.5, zorder=4)
            ends.append((ys[-1], label, color))
            all_y += ys
            print(model, run_name, " ".join(f"{x}:{y:.1f}{'*' if (x, y) in unstable else ''}" for x, y in zip(RATES, ys)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8.5, loc="left", pad=4)
        ax.set_xlim(4.6, 33)
        range_frame(ax, "x", RATES, "{:.0f}")  # ejes solo con los extremos
        ax.tick_params(labelsize=7.5, length=2.5)
    lo, hi = min(all_y), max(all_y)
    for ax in axes:
        range_frame(ax, "y", all_y)
    axes[0].set_yticks([lo, hi], [f"{lo:,.0f}".replace(",", " "), f"{hi:,.0f}".replace(",", " ")])
    # etiquetas directas a la derecha del panel del modelo ajustado
    labels_y = spread_log([e[0] for e in ends], gap=0.3)
    for (y, label, color), ly in zip(ends, labels_y):
        ax.annotate(label, (30, y), xytext=(37, ly), fontsize=7, color=darker(color), va="center", ha="left",
                    annotation_clip=False, arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=0, shrinkB=0))
    axes[0].text(4.8, max(all_y), "× la cola crece sin límite", fontsize=7, color=darker(GREY), va="center")
    axes[0].set_ylabel("Latencia mediana de detección (s)", fontsize=8)
    fig.supxlabel("Ritmo de llegada (eventos/s)", fontsize=8, y=0.035)
    fig.subplots_adjust(left=0.09, right=0.76, top=0.9, bottom=0.2, wspace=0.08)
    save(fig, "sim_latencia")


if __name__ == "__main__":
    main()
