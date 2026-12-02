"""Figuras de la sección Caché semántica: una por variante, sobre el ejemplo del texto.

  cache_lote.pdf            — lote 3: el lote completo pasa al modelo de embeddings como un solo vector
                              y se compara con el del lote 1, guardado como normal.
  cache_evento_ejemplo.pdf  — lote 2, variante por similitud: A y B se encuentran por su clave exacta;
                              C es nuevo, solo él pasa al modelo de embeddings, no tiene un evento
                              parecido y queda desconocido; el lote va al SLM y C queda sospechoso.
  via_rapida.pdf            — lote 4: A normal y C sospechoso, sin desconocidos: alerta sin el SLM.

Se dibujan al ancho de texto (6.3 pulgadas) para que las fuentes no se reduzcan.
Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/metodologia/cache_variantes.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.transforms import Bbox

OUT = Path(__file__).parent
W = 6.3
FS, FS_S = 7.5, 6.8
INK, INK2, GRID = "#191919", "#555555", "#c8c8c8"
BLUE, ORANGE, GRAY, LIGHT = "#257de0", "#e0601e", "#8c8c8c", "#f4f4f4"
LINES = {"A": "Completed 200 OK", "B": "Mapped to AdController", "C": "Failed to complete request"}
EV_FILL = {"A": "#eef3fb", "B": "#eef3fb", "C": "#fde9df"}
EV_EDGE = {"A": BLUE, "B": BLUE, "C": ORANGE}
SHADES = ["#f2f2f2", "#dbe8f9", "#b9d3f3", "#92bbec", "#6aa2e5", "#448add", "#257de0"]
VEC = [3, 1, 4, 1, 5, 2, 6, 5]
LINE_H = 0.22


def canvas(h):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name, y_min):
    """PDF y PNG, recortando el margen vacío por debajo de ``y_min`` (pulgadas)."""
    h = fig.get_figheight()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 200})):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches=Bbox([[0, y_min], [W, h]]), **kw)


def box(ax, x, y, w, h, text, fc=LIGHT, ec=GRID, fs=FS, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, fontsize=fs, ha="center", va="center", color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.2)


def arrow(ax, x0, y0, x1, y1, label=None, below=False):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, color=INK2, lw=0.9))
    if label:
        y = min(y0, y1) - 0.05 if below else max(y0, y1) + 0.05
        ax.text((x0 + x1) / 2, y, label, fontsize=6.5, color=INK2, ha="center", va="top" if below else "bottom")


def chip(ax, x, y, text, color, w=0.85):
    ax.add_patch(FancyBboxPatch((x, y - 0.08), w, 0.16, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=color, ec="none"))
    ax.text(x + w / 2, y, text, fontsize=6.5, color="white", ha="center", va="center")


def batch(ax, y_top, name, events, w=1.72):
    """Lote como sus líneas de log; devuelve la y central de cada línea."""
    h = len(events) * LINE_H + 0.32
    ax.add_patch(FancyBboxPatch((0, y_top - h), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="white", ec=GRID, lw=0.9))
    ax.text(0.08, y_top - 0.06, name, fontsize=FS, fontweight="bold", va="top", color=INK)
    ys = []
    for k, e in enumerate(events):
        top = y_top - 0.3 - k * LINE_H
        ax.add_patch(Rectangle((0.08, top - LINE_H + 0.04), w - 0.16, LINE_H - 0.05, fc=EV_FILL[e],
                               ec=EV_EDGE[e], lw=0.7))
        cy = top - LINE_H / 2 + 0.015
        ax.text(0.13, cy, e, fontsize=FS, fontweight="bold", color=EV_EDGE[e], va="center")
        ax.text(0.28, cy, LINES[e], fontsize=6.3, family="DejaVu Sans Mono", color=INK, va="center")
        ys.append(cy)
    return ys


def vector(ax, x, y, cell=0.09):
    for k, v in enumerate(VEC):
        ax.add_patch(Rectangle((x + k * cell, y - 0.05), cell, 0.1, fc=SHADES[v], ec="white", lw=0.4))
    return x + len(VEC) * cell


def cache_lote():
    fig, ax = canvas(1.6)
    ys = batch(ax, 1.5, "Lote 3", ["A", "B"])
    mid = sum(ys) / 2
    arrow(ax, 1.76, mid, 2.42, mid, "todo el lote")
    box(ax, 2.42, mid - 0.22, 0.95, 0.44, "Embedding")
    arrow(ax, 3.37, mid, 3.55, mid)
    end = vector(ax, 3.57, mid)
    arrow(ax, end + 0.03, mid, end + 0.55, mid, "¿parecido?")
    cx = end + 0.55
    ax.add_patch(FancyBboxPatch((cx, mid - 0.24), W - cx - 0.02, 0.48, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="white", ec=GRID, lw=0.9))
    ax.text(cx + 0.08, mid + 0.17, "Caché", fontsize=FS, fontweight="bold", va="top")
    vector(ax, cx + 0.08, mid - 0.09, cell=0.045)
    ax.text(cx + 0.47, mid - 0.09, "lote 1", fontsize=6.5, va="center")
    chip(ax, cx + 0.86, mid - 0.09, "normal", BLUE, w=0.5)
    ax.text(1.76, 0.5, "Sí: reutiliza «normal», sin SLM.    No: va al SLM y se guarda.", fontsize=FS_S,
            color=INK, va="center")
    save(fig, "cache_lote", 0.38)


def cache_evento():
    fig, ax = canvas(2.3)
    ys = batch(ax, 2.2, "Lote 2", ["A", "B", "C"])
    x_key = 2.05
    ax.text(x_key, ys[0] + 0.2, "1. Clave exacta", fontsize=6.5, color=INK2, va="bottom")
    ax.text(3.55, ys[0] + 0.2, "2. Solo si es nueva", fontsize=6.5, color=INK2, va="bottom")
    for y in ys:
        arrow(ax, 1.76, y, x_key, y)
    # A y B: clave conocida -> estado guardado
    for y in ys[:2]:
        ax.text(x_key + 0.05, y, "conocida", fontsize=6.5, color=INK, va="center")
        arrow(ax, x_key + 0.62, y, 4.95, y)
        chip(ax, 4.95, y, "normal", BLUE)
    # C: clave nueva -> embedding -> sin parecido -> desconocido
    yc = ys[2]
    ax.text(x_key + 0.05, yc, "nueva", fontsize=6.5, color=ORANGE, va="center", fontweight="bold")
    arrow(ax, x_key + 0.45, yc, 3.55, yc)
    box(ax, 3.55, yc - 0.13, 0.85, 0.26, "Embedding", fs=6.8)
    arrow(ax, 4.4, yc, 4.95, yc, "sin parecido", below=True)
    chip(ax, 4.95, yc, "desconocido", GRAY)
    # hay un desconocido: el lote va al SLM; su respuesta fija el estado de C
    ys_slm = yc - 0.62
    arrow(ax, 5.37, yc - 0.1, 5.37, ys_slm + 0.2)
    ax.text(5.45, (yc + ys_slm) / 2 + 0.02, "lote al SLM", fontsize=6.5, color=INK2, va="center")
    box(ax, 5.05, ys_slm - 0.2, 0.85, 0.4, "SLM", fs=7.5)
    y_n, y_e = ys_slm + 0.12, ys_slm - 0.2
    for y, resp, est, col, resto, below in ((y_n, "responde normal", "normal", BLUE, "", False),
                                            (y_e, "responde error", "sospechoso", ORANGE,
                                             "A y B siguen normal", True)):
        arrow(ax, 5.05, y, 3.95 if resto else 3.0, y)
        ax.text((5.05 + (3.95 if resto else 3.0)) / 2, y + (-0.06 if below else 0.06), resp, fontsize=6.5,
                color=col, fontweight="bold", ha="center", va="top" if below else "bottom")
        ax.text(1.0, y, "C pasa a", fontsize=FS_S, va="center")
        chip(ax, 1.58, y, est, col)
        if resto:
            ax.text(2.53, y, resto, fontsize=FS_S, va="center", color=INK2)
    save(fig, "cache_evento_ejemplo", y_e - 0.25)


def via_rapida():
    fig, ax = canvas(1.25)
    ys = batch(ax, 1.15, "Lote 4", ["A", "C"])
    mid = sum(ys) / 2
    for y, (label, color) in zip(ys, [("normal", BLUE), ("sospechoso", ORANGE)]):
        arrow(ax, 1.76, y, 2.2, y)
        chip(ax, 2.22, y, label, color)
    arrow(ax, 3.12, mid, 3.5, mid)
    ax.text(3.55, mid, "Ningún desconocido", fontsize=FS_S, color=INK, va="center")
    arrow(ax, 4.85, mid, 5.15, mid)
    box(ax, 5.15, mid - 0.2, 1.13, 0.4, "Alerta, sin SLM", fc="#fde9df", ec=ORANGE, fs=7)
    save(fig, "via_rapida", 0.3)


if __name__ == "__main__":
    cache_lote()
    cache_evento()
    via_rapida()
    print("guardadas en", OUT)
