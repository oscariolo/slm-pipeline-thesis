"""Figura de la sección 4.5.4: latencia mediana de detección en función del ritmo de llegada.

Recalcula el modelo de colas de simulation/analyze_experiment.py sobre las ejecuciones en modo de
velocidad máxima, con cada tiempo de proceso limitado a 30 s (sección 3.8.4: excluye la pausa de
unas tres horas del equipo del modelo base). Solo el modelo base (las ejecuciones a ritmo fijo que
validaron el modelo de colas fueron de ese modelo, y los tiempos de los dos modelos no son comparables
porque corrieron en equipos distintos), con el SLM sin caché y las principales configuraciones de caché (sin la caché por evento de 0.85,
que casi coincide con la de 0.97); los ritmos
inestables (tiempo medio de proceso mayor que el intervalo entre lotes) se marcan con una cruz.
Mismos colores por método que uso_slm_flujo.py; leyenda debajo de la figura con el texto en el color
de su curva un tono más oscuro; sin cuadrícula; el eje y
marcado solo en sus extremos y el eje x en los cuatro ritmos evaluados.

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/sim_latencia.py [../Tesis/scripts]
"""
import statistics
import sys

from matplotlib.lines import Line2D

from _estilo import GREY, SCRIPTS, plt, range_frame, save, setup

sys.path.insert(0, str(SCRIPTS))
import simulation.analyze_experiment as ae  # noqa: E402

EXP = SCRIPTS / "analysis/experiments/qwen35_stream_qwen3emb06b_batchinj"
CAP_S = 30.0
RATES = [5, 10, 20, 30]
MODEL = "qwen35"  # solo el modelo base: las ejecuciones de ambos modelos corrieron en equipos distintos
SERIES = [  # (carpeta de la ejecución, etiqueta, color, grosor), colores de uso_slm_flujo.py
    ("slm", "SLM sin caché", GREY, 1.1),
    ("batch_0.99", "Caché por lote de 0.99", "#0072B2", 1.3),
    ("event_exact", "Caché por evento exacta", "#CC79A7", 1.3),
    ("event_0.97", "Caché por evento de 0.97", "#009E73", 1.6),
    ("fastpath_0.99", "Vía rápida de 0.99", "#D55E00", 1.3),
]  # la caché por evento de 0.85 se omite: casi coincide con la de 0.97

def darker(color, k=0.66):
    """Mismo tono que la línea, un poco más oscuro, para el texto de su etiqueta."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#{:02x}{:02x}{:02x}".format(*(round(c * k) for c in (r, g, b)))


_raw_service = ae.service_time


def capped_service(batch):
    s = _raw_service(batch)
    return None if s is None else min(s, CAP_S)


ae.service_time = capped_service  # queue_model_latencies usa esta función del módulo


def main():
    setup()
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    all_y = []
    for run_name, label, color, lw in SERIES:
        run = ae.load_run(EXP / MODEL / run_name)
        ys, unstable = [], []
        for rate in RATES:
            lat, _, stable = ae.queue_model_latencies(run, float(rate))
            ys.append(statistics.median(lat))
            if not stable:
                unstable.append((rate, ys[-1]))
        ax.plot(RATES, ys, color=color, lw=lw, ls=":" if run_name == "slm" else "-", marker="o", ms=2.5, zorder=3)
        if unstable:
            ax.plot(*zip(*unstable), "x", color=color, ms=6.5, mew=1.5, zorder=4)
        all_y += ys
        print(MODEL, run_name, " ".join(f"{x}:{y:.1f}{'*' if (x, y) in unstable else ''}" for x, y in zip(RATES, ys)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(4.6, 33)
    range_frame(ax, "x", RATES, "{:.0f}")
    ax.set_xticks(RATES, [str(r) for r in RATES])  # el eje x conserva los cuatro ritmos evaluados
    lo, hi = min(all_y), max(all_y)
    range_frame(ax, "y", all_y)
    ax.set_yticks([lo, hi], [f"{lo:,.0f}".replace(",", " "), f"{hi:,.0f}".replace(",", " ")])
    ax.tick_params(labelsize=7.5, length=2.5)
    ax.set_xlabel("Ritmo de llegada (eventos/s)", fontsize=8)
    ax.set_ylabel("Latencia mediana de detección (s)", fontsize=8)
    # leyenda debajo de la figura, con el texto en el color de cada curva (un tono más oscuro)
    handles = [Line2D([], [], color=color, lw=lw, ls=":" if run_name == "slm" else "-", marker="o", ms=2.5)
               for run_name, _, color, lw in SERIES]
    labels = [label for _, label, _, _ in SERIES]
    handles.append(Line2D([], [], color=GREY, ls="none", marker="x", ms=6, mew=1.5))
    labels.append("La cola crece sin límite")
    leg = fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7,
                     bbox_to_anchor=(0.5, 0.0), handlelength=2.4, columnspacing=1.4)
    for text, color in zip(leg.get_texts(), [c for _, _, c, _ in SERIES] + [GREY]):
        text.set_color(darker(color))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.97, bottom=0.3)
    save(fig, "sim_latencia")


if __name__ == "__main__":
    main()
