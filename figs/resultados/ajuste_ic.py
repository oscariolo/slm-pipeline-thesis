"""Figuras de la sección 4.4: Qwen3.5-9B base y ajustado (con y sin umbral) sobre los 892 lotes de prueba, con IC del 95 %
(una figura por métrica: ajuste_ic_{precision,recall,f1,mcc}.pdf/.svg).

Lee per_model.csv (valor e IC bootstrap) y pairwise.csv / omnibus.csv (permutación pareada, Holm) de
analysis/significance/finetune_test. Una figura por métrica; corchetes con el valor p ajustado de dos pares:
base frente a ajustado y base con umbral frente a ajustado. El recall va en gris porque la prueba global no
rechazó la igualdad. Círculos: respuesta directa; rombos: con umbral (como en pr_ajuste).

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/ajuste_ic.py [../Tesis/scripts]
"""
import csv

from _estilo import GREY, OI, SCRIPTS, plt, range_frame, save, setup

SIG = SCRIPTS / "analysis/significance/finetune_test"
VARIANTS = [  # (clave, etiqueta, color, marcador), de arriba hacia abajo
    ("lora", "Ajustado", OI[0], "o"),
    ("lora__thr", "Ajustado con umbral", OI[0], "D"),
    ("base__thr", "Base con umbral", OI[1], "D"),
    ("base", "Base", OI[1], "o"),
]
METRICS = [("precision", "Precisión"), ("recall", "Recall"), ("f1_score", "$F_1$"), ("matthews_corrcoef", "MCC")]
BRACKETS = [("base", "lora"), ("base__thr", "lora")]
SHORT = {"precision": "precision", "recall": "recall", "f1_score": "f1", "matthews_corrcoef": "mcc"}


def fmt_p(p):
    return "$p < 0.001$" if p < 0.001 else ("n.s." if p >= 0.05 else f"$p = {p:.3f}$")


def load():
    with open(SIG / "per_model.csv", encoding="utf-8") as f:
        rows = {r["model"]: r for r in csv.DictReader(f)}
    assert set(rows) == {v[0] for v in VARIANTS} and all(r["n_graded"] == "892" for r in rows.values())
    with open(SIG / "omnibus.csv", encoding="utf-8") as f:
        omni = {r["metric"]: r["rejected"] == "True" for r in csv.DictReader(f)}
    with open(SIG / "pairwise.csv", encoding="utf-8") as f:
        pw = {(r["metric"], frozenset((r["model_a"], r["model_b"]))): float(r["p_holm"]) for r in csv.DictReader(f)}
    return rows, omni, pw


def main():
    setup()
    rows, omni, pw = load()
    n = len(VARIANTS)
    y = {key: n - 1 - i for i, (key, *_) in enumerate(VARIANTS)}
    for metric, title in METRICS:  # una figura por métrica
        fig, ax = plt.subplots(figsize=(5.2, 2.0))
        rejected = omni[metric]
        ax.set_xlim(0, 1.4)  # el espacio a la derecha de 1.0 es para los corchetes
        for key, label, color, marker in VARIANTS:
            r = rows[key]
            v, lo, hi = float(r[metric]), float(r[f"{metric}_ci_low"]), float(r[f"{metric}_ci_high"])
            c = color if rejected else GREY
            ax.errorbar(v, y[key], xerr=[[v - lo], [hi - v]], fmt=marker, color=c, ms=5 if marker == "o" else 4.2,
                        lw=1.1, zorder=3)
        if rejected:  # corchete interior (base con umbral-ajustado) y exterior (base-ajustado)
            for (a, b), xb in zip(BRACKETS, (1.16, 1.04)):
                p = pw[(metric, frozenset((a, b)))]
                ax.plot([xb - 0.015, xb, xb, xb - 0.015], [y[a], y[a], y[b], y[b]], color="black", lw=0.7)
                ax.text(xb + 0.012, (y[a] + y[b]) / 2, fmt_p(p), va="center", ha="left", fontsize=7)
            ax.set_xlabel(f"{title} (barras: IC 95 %)")
        else:
            ax.set_xlabel(f"{title} (barras: IC 95 %); diferencias no significativas", color=GREY)
        range_frame(ax, "x", [float(rows[k][metric]) for k, *_ in VARIANTS])  # marcas en el mínimo y el máximo
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks([y[k] for k, *_ in VARIANTS], [lab for _, lab, *_ in VARIANTS])
        for lab, (_, _, color, _) in zip(ax.get_yticklabels(), VARIANTS):
            lab.set_color(color if rejected else GREY)
        fig.tight_layout()
        save(fig, f"ajuste_ic_{SHORT[metric]}", svg=True)
        plt.close(fig)
    for key, label, *_ in VARIANTS:
        print(f"{label:22s}", "  ".join(f"{m[:4]} {float(rows[key][m]):.3f} [{float(rows[key][m + '_ci_low']):.3f}, "
                                        f"{float(rows[key][m + '_ci_high']):.3f}]" for m, _ in METRICS))
    for m, _ in METRICS:
        print(m, "omnibus", omni[m], {f"{a}-{b}": pw.get((m, frozenset((a, b)))) for a, b in BRACKETS})


if __name__ == "__main__":
    main()
