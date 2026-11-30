"""Figura de la sección 4.5.2: MCC frente a la proporción de lotes enviados al SLM, por método de caché, con el modelo
base y el ajustado, sobre los 912 lotes de prueba del flujo (49 incidentes).

Lee, de analysis/significance/stream__qwen35_stream_qwen3emb06b_batchinj__test:
  <config>/per_model.csv        MCC e IC bootstrap del 95 % de cada modelo;
  summary.csv                   valor p ajustado (Holm) de la diferencia de MCC entre ambos modelos;
  <config>/runs/<modelo>/log_analysis.jsonl + <config>/ground_truth.jsonl
                                proporción de lotes de prueba con route == "slm" (uso del SLM; coincide con la tabla 4.7).
Un panel por método; línea discontinua: MCC del SLM solo de cada modelo. Marcador hueco: la diferencia de MCC entre
ambos modelos en esa configuración no fue significativa.

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/sim_metodos_uso_slm.py [../Tesis/scripts]
"""
import csv
import json



from _estilo import OI, SCRIPTS, plt, range_frame, save, setup

SIG = SCRIPTS / "analysis/significance/stream__qwen35_stream_qwen3emb06b_batchinj__test"
MODELS = [("qwen35", "Base", OI[1]), ("qwen35_logft", "Ajustado", OI[0])]
METHODS = [  # (prefijo, título, marcador, umbrales, umbrales extremos que se rotulan: alineación)
    ("batch", "Caché por lote", "o", ["0.9", "0.95", "0.97", "0.98", "0.99", "0.995"], {"0.9": "left", "0.995": "center"}),
    ("event", "Caché por evento", "s", ["exact", "0.995", "0.99", "0.98", "0.97", "0.95", "0.9", "0.85"],
     {"0.85": "center", "exact": "center"}),
    ("fastpath", "Vía rápida", "^", ["exact", "0.995", "0.99"], {"0.99": "right", "exact": "left"}),
]
LABEL = {"exact": "exacta", "0.9": "0.90"}


def slm_share(config, model):
    with open(SIG / config / "ground_truth.jsonl", encoding="utf-8") as f:
        ids = {json.loads(line)["batch_id"] for line in f}
    assert len(ids) == 912, (config, len(ids))
    total = slm = 0
    with open(SIG / config / "runs" / model / "log_analysis.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["batch_id"] in ids:
                total += 1
                slm += r["route"] == "slm"
    assert total == 912, (config, model, total)
    return 100 * slm / total


def mcc(config):
    with open(SIG / config / "per_model.csv", encoding="utf-8") as f:
        return {r["model"]: tuple(float(r[k]) for k in ("matthews_corrcoef", "matthews_corrcoef_ci_low",
                                                          "matthews_corrcoef_ci_high")) for r in csv.DictReader(f)}


def load():
    with open(SIG / "summary.csv", encoding="utf-8") as f:
        p = {r["config"]: float(r["p_holm"]) for r in csv.DictReader(f) if r["metric"] == "matthews_corrcoef"}
    configs = ["slm"] + [f"{m}_{t}" for m, _, _, ts, _ in METHODS for t in ts]
    data = {}
    for c in configs:
        vals = mcc(c)
        data[c] = {m: (slm_share(c, m), *vals[m]) for m, *_ in MODELS}
        data[c]["p"] = p[c]
    return data


def main():
    setup()
    data = load()
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.0), sharey=True)
    for ax, (prefix, title, marker, thresholds, extremes) in zip(axes, METHODS):
        for model, mlabel, color in MODELS:
            ref = data["slm"][model][1]
            ax.axhline(ref, color=color, ls="--", lw=0.8, alpha=0.8, zorder=1)
            pts = []
            for t in thresholds:
                c = f"{prefix}_{t}"
                x, v, lo, hi = data[c][model]
                sig = data[c]["p"] < 0.05
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt=marker, color=color, ms=4.2, lw=0.8,
                            ecolor=color, elinewidth=0.8, alpha=0.9, mfc=color if sig else "white", mew=1.0, zorder=3)
                pts.append((x, v, t))
            pts.sort()
            ax.plot([q[0] for q in pts], [q[1] for q in pts], color=color, lw=0.9, alpha=0.7, zorder=2)
            if model == "qwen35":  # umbrales extremos, debajo del IC del modelo base
                for x, v, t in pts:
                    if t in extremes:
                        ha = extremes[t]
                        dx = {"left": -2, "right": 2, "center": 0}[ha]
                        ax.annotate(LABEL.get(t, t), (x, data[f"{prefix}_{t}"][model][2]), xytext=(dx, -3),
                                    textcoords="offset points", ha=ha, va="top", fontsize=7, color="0.25")
        ax.set_xscale("log")
        ax.set_xlim(0.7, 130)
        uso = [data[f"{prefix}_{t}"][m][0] for t in thresholds for m, *_ in MODELS]
        range_frame(ax, "x", uso, "{:.1f}")  # marcas en el mínimo y el máximo del uso del SLM
        ax.set_title(title)
    axes[0].set_ylim(0.1, 1.04)
    mccs = [d[m][1] for c, d in data.items() if c != "slm" for m, *_ in MODELS]
    for ax in axes:
        range_frame(ax, "y", mccs)  # marcas en el mínimo y el máximo del MCC
    axes[0].set_ylabel("MCC en los lotes de prueba (IC 95 %)")
    # Etiquetas directas de los modelos y de la referencia del SLM solo
    ax = axes[2]
    for model, mlabel, color in MODELS:
        ref = data["slm"][model][1]
        ax.text(0.9, ref + 0.012, f"SLM solo, {mlabel.lower()}", color=color, fontsize=6.5, ha="left", va="bottom")
    for model, mlabel, color in MODELS:
        x, v, *_ = data["batch_0.95"][model]
        axes[0].annotate(mlabel, (x, v), xytext=(-5, 5 if model == "qwen35_logft" else -5), textcoords="offset points",
                         ha="right", va="bottom" if model == "qwen35_logft" else "top", color=color, fontsize=7.5,
                         fontweight="bold")
    fig.tight_layout(w_pad=0.6, rect=(0, 0.05, 1, 1))
    fig.text(0.55, 0.01, "Lotes de prueba enviados al SLM (%, escala logarítmica)", ha="center", fontsize=8.5)
    save(fig, "sim_metodos_uso_slm", svg=True)
    for c, d in data.items():
        print(f"{c:15s}", "  ".join(f"{m} uso {d[m][0]:5.1f} MCC {d[m][1]:.2f} [{d[m][2]:.2f}, {d[m][3]:.2f}]"
                                    for m, *_ in MODELS), f"p_holm {d['p']:.3f}")


if __name__ == "__main__":
    main()
