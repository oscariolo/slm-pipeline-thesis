"""Figuras de la sección Caché semántica, con lotes reales del flujo de la simulación.

Los casos provienen de la simulación con Qwen3.5-9B base (experimento
qwen35_stream_qwen3emb06b_batchinj) y se obtuvieron con cache_casos_reales.py, que reconstruye el
flujo y repite la lógica de la caché sobre las respuestas registradas del SLM (0 discrepancias de ruta
frente a los registros de las ejecuciones event_exact y fastpath_exact; similitudes iguales a las
registradas en batch_0.99). Los lotes se resumen por tipo de evento enmascarado; los correos de los
usuarios se omiten.

  cache_lote.pdf            — caché por lote (umbral 0.99): lote 10 ~ lote 9 (0.994, reutiliza normal);
                              lote 11 ~ lote 7 (0.977, va al SLM).
  cache_evento_ejemplo.pdf  — caché por evento (variante exacta): lotes 12, 13 y 22 (este último, con un error).
  via_rapida.pdf            — vía rápida (variante exacta): lote 591, alerta sin el SLM.

Se dibujan al ancho de texto (6.3 pulgadas) para que las fuentes no se reduzcan.
Uso (desde slm-pipeline-thesis/):
  ../Tesis/TesisPipelineDev/scripts/.venv/bin/python figs/metodologia/cache_variantes.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.transforms import Bbox

OUT = Path(__file__).parent
W = 6.3
FS, FS_S, FS_M = 7.5, 6.8, 6.0
INK, INK2, GRID = "#191919", "#555555", "#c8c8c8"
BLUE, ORANGE, GRAY, LIGHT = "#257de0", "#e0601e", "#8c8c8c", "#f4f4f4"
BLUE_BG, ORANGE_BG = "#eef3fb", "#fde9df"
MONO = "DejaVu Sans Mono"


def canvas(h):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name, y_min=0.0):
    """Vectorial (PDF, que usa la tesis, y SVG) y PNG de vista previa, con un margen para no cortar los bordes."""
    for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 300})):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.04, **kw)
    plt.close(fig)


def rbox(ax, x, y, w, h, fc="white", ec=GRID, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=lw))


def box(ax, x, y, w, h, text, fc=LIGHT, ec=GRID, fs=FS, bold=True):
    rbox(ax, x, y, w, h, fc, ec)
    ax.text(x + w / 2, y + h / 2, text, fontsize=fs, ha="center", va="center", color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.2)


def arrow(ax, x0, y0, x1, y1, label=None, color=INK2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, color=color, lw=0.9))
    if label:
        ax.text((x0 + x1) / 2, max(y0, y1) + 0.04, label, fontsize=6.5, color=INK2, ha="center", va="bottom")


def lot(ax, x, y_top, w, title, rows, row_h=0.15):
    """Lote resumido: título y filas (n, texto) con el número de eventos de cada tipo."""
    h = 0.27 + len(rows) * row_h + 0.06
    rbox(ax, x, y_top - h, w, h)
    ax.text(x + 0.07, y_top - 0.05, title, fontsize=FS, fontweight="bold", va="top", color=INK)
    for k, (n, text) in enumerate(rows):
        y = y_top - 0.31 - k * row_h
        ax.text(x + 0.34, y, f"{n}×", fontsize=FS_M, ha="right", va="center", color=INK2)
        ax.text(x + 0.39, y, text, fontsize=FS_M, family=MONO, va="center", color=INK)
    return y_top - h, y_top - h / 2


def diamond(ax, cx, cy, w, h, text):
    ax.add_patch(Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
                         closed=True, fc=LIGHT, ec=INK2, lw=0.9))
    ax.text(cx, cy, text, fontsize=6.6, ha="center", va="center", fontweight="bold", color=INK, linespacing=1.15)


def chip(ax, x, y, text, color, w):
    ax.add_patch(FancyBboxPatch((x, y - 0.08), w, 0.16, boxstyle="round,pad=0,rounding_size=0.04", fc=color, ec="none"))
    ax.text(x + w / 2, y, text, fontsize=6.3, color="white", ha="center", va="center")


# ---------------------------------------------------------------- caché por lote
LOTE_10 = [(36, "Mapped to …AdController#…"), (7, "GET \"/ms/users/api/ad?email=…\""), (7, "Completed <NUM> OK")]
LOTE_11 = [(28, "Mapped to …AdController#…"), (9, "Completed <NUM> OK"), (6, "GET \"/ms/users/api/ad?email=…\""),
           (6, "Mapped to …UcuencaUserController#…"), (1, "POST \"…/getUserByCriteria\"")]


def cache_lote():
    fig, ax = canvas(2.32)
    xl, wl = 0.0, 2.2
    cases = [(2.27, "Lote 10", LOTE_10, "lote 9 (normal), similitud 0.994", True),
             (1.13, "Lote 11", LOTE_11, "lote 7 (normal), similitud 0.977", False)]
    for y_top, title, rows, best, hit in cases:
        _, mid = lot(ax, xl, y_top, wl, title, rows)
        arrow(ax, wl + 0.03, mid, wl + 0.2, mid)
        box(ax, wl + 0.2, mid - 0.2, 0.72, 0.4, "Embedding\ndel lote", fs=6.8)
        dx = wl + 0.92 + 0.17 + 0.68
        arrow(ax, wl + 0.92, mid, dx - 0.68, mid)
        diamond(ax, dx, mid, 1.36, 0.6, "¿Se parece a un\nlote guardado?")
        ax.text(dx, mid - 0.36, f"más parecido: {best}", fontsize=6.0, color=INK2, ha="center", va="top")
        x_out = dx + 0.68 + 0.6
        if hit:
            arrow(ax, dx + 0.68, mid, x_out, mid, "sí (≥ 0.99)")
            box(ax, x_out, mid - 0.2, W - x_out - 0.02, 0.4, "Reutiliza\n«normal», sin SLM", fc=BLUE_BG, ec=BLUE, fs=6.3)
        else:
            arrow(ax, dx + 0.68, mid, x_out, mid, "no (< 0.99)")
            box(ax, x_out, mid - 0.2, W - x_out - 0.02, 0.4, "Va al SLM\ny se guarda", fc=ORANGE_BG, ec=ORANGE, fs=6.8)
    save(fig, "cache_lote")


# ---------------------------------------------------------------- caché por evento
def state_rows(ax, cx, y, rows):
    """rows: (color, etiqueta del chip, ejemplo opcional, que va debajo del chip), centradas en cx.
    Devuelve la y final."""
    for color, label, text in rows:
        chip(ax, cx - 0.55, y, label, color, w=1.1)
        if text:
            y -= 0.19
            ax.text(cx, y, text, fontsize=FS_M, family=MONO, ha="center", va="center", color=INK2)
        y -= 0.25
    return y + 0.25


def column(ax, x, w, title, before, decision, dec_color, after):
    top = 2.5
    ax.text(x + w / 2, top, title, fontsize=FS, fontweight="bold", ha="center", va="top", color=INK)
    rbox(ax, x, 0.02, w, top - 0.2, fc="white")
    ax.text(x + w / 2, top - 0.3, "Eventos distintos del lote", fontsize=6.3, color=INK2, ha="center", va="center")
    y_end = state_rows(ax, x + w / 2, top - 0.52, before)
    yd = 1.12
    arrow(ax, x + w / 2, y_end - 0.12, x + w / 2, yd + 0.17)
    box(ax, x + 0.08, yd - 0.17, w - 0.16, 0.34, decision, fc=BLUE_BG if dec_color == BLUE else ORANGE_BG,
        ec=dec_color, fs=6.6)
    arrow(ax, x + w / 2, yd - 0.17, x + w / 2, yd - 0.4)
    ax.text(x + w / 2, yd - 0.5, "Después", fontsize=6.3, color=INK2, ha="center", va="center")
    state_rows(ax, x + w / 2, yd - 0.72, after)


def cache_evento():
    fig, ax = canvas(2.52)
    w, gap = 2.04, 0.09
    column(ax, 0, w, "Lote 12",
           [(BLUE, "9 normales", ""), (GRAY, "1 desconocido", "Google user found: <correo>")],
           "Va al SLM: normal", BLUE,
           [(BLUE, "10 normales", "")])
    column(ax, w + gap, w, "Lote 13",
           [(BLUE, "6 normales", "")],
           "Normal, sin SLM", BLUE,
           [(BLUE, "6 normales", "")])
    column(ax, 2 * (w + gap), w, "Lote 22",
           [(BLUE, "3 normales", ""), (GRAY, "20 desconocidos", "p. ej., ORA-<NUM>: integrity…")],
           "Va al SLM: error", ORANGE,
           [(BLUE, "3 normales", ""), (ORANGE, "20 sospechosos", "")])
    save(fig, "cache_evento_ejemplo")


# ---------------------------------------------------------------- vía rápida
def via_rapida():
    fig, ax = canvas(1.05)
    rbox(ax, 0, 0.05, 3.62, 0.95)
    ax.text(0.07, 0.95, "Lote 591: eventos distintos", fontsize=FS, fontweight="bold", va="top")
    chip(ax, 0.08, 0.58, "10 normales", BLUE, w=1.02)
    chip(ax, 0.08, 0.3, "1 sospechoso", ORANGE, w=1.02)
    ax.text(1.16, 0.32, "Failed to complete request:\njava.lang.ArrayIndexOutOfBounds…", fontsize=FS_M, family=MONO,
            va="center", color=INK, linespacing=1.15)
    ax.text(1.16, 0.12, "sospechoso desde el lote 395", fontsize=6.0, color=INK2, va="center")
    arrow(ax, 3.65, 0.52, 3.95, 0.52)
    ax.text(4.0, 0.52, "Ningún\ndesconocido", fontsize=FS_S, color=INK, va="center", linespacing=1.15)
    arrow(ax, 4.82, 0.52, 5.1, 0.52)
    box(ax, 5.1, 0.32, W - 5.12, 0.4, "Alerta,\nsin SLM", fc=ORANGE_BG, ec=ORANGE, fs=7)
    save(fig, "via_rapida")


if __name__ == "__main__":
    cache_lote()
    cache_evento()
    via_rapida()
    print("guardadas en", OUT)
