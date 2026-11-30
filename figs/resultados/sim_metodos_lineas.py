"""Figuras de la sección 4.5 en el estilo de uso_slm_flujo (un panel por modelo, una línea por método de caché, el SLM
solo como referencia punteada y leyenda debajo). Reemplazan en el texto a sim_tradeoff y sim_metodos_uso_slm.

  sim_lineas_detectados  incidentes detectados (de 216) en el flujo completo, frente al % de lotes enviados al SLM;
  sim_lineas_fa          falsas alarmas en el flujo completo, frente al % de lotes enviados al SLM;
  sim_lineas_mcc         MCC en los 912 lotes de prueba del flujo, frente al % de esos lotes enviados al SLM.

Cada punto de una línea es un umbral del método. Datos del flujo completo:
analysis/experiments/qwen35_stream_qwen3emb06b_batchinj/report/summary.csv (modo de velocidad máxima). Datos de los lotes
de prueba: analysis/significance/stream__qwen35_stream_qwen3emb06b_batchinj__test (MCC en per_model.csv; uso del SLM
con route == "slm" en runs/<modelo>/log_analysis.jsonl, restringido a ground_truth.jsonl).

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/resultados/sim_metodos_lineas.py [../Tesis/scripts]
"""
import csv
import json

from _estilo import APPROACH, SCRIPTS, plt, save, setup

SUMMARY = SCRIPTS / "analysis/experiments/qwen35_stream_qwen3emb06b_batchinj/report/summary.csv"
TEST = SCRIPTS / "analysis/significance/stream__qwen35_stream_qwen3emb06b_batchinj__test"
MODELS = [("qwen35", "Modelo base"), ("qwen35_logft", "Modelo ajustado")]
METHODS = {  # método -> umbrales (nombres de carpeta en TEST)
    "batch": ["0.9", "0.95", "0.97", "0.98", "0.99", "0.995"],
    "event": ["exact", "0.995", "0.99", "0.98", "0.97", "0.95", "0.9", "0.85"],
    "fastpath": ["exact", "0.995", "0.99"],
}
STYLE = {"batch": "-", "event": "-", "fastpath": "-."}


def load_full():
    """{(modelo, método): [(uso %, detectados, falsas alarmas)]} y la referencia del SLM solo."""
    with open(SUMMARY, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "throughput"]
    out, ref = {}, {}
    for model, _ in MODELS:
        sel = [r for r in rows if r["model"] == model]
        assert len(sel) == 18, (model, len(sel))
        for r in sel:
            pt = (100 * float(r["slm_share"]), int(r["detected"]), int(r["fp"]))
            if r["approach"] == "slm":
                ref[model] = pt
            else:
                out.setdefault((model, r["approach"]), []).append(pt)
    for k in out:
        out[k].sort()
    return out, ref


def slm_share_test(config, model):
    with open(TEST / config / "ground_truth.jsonl", encoding="utf-8") as f:
        ids = {json.loads(line)["batch_id"] for line in f}
    total = slm = 0
    with open(TEST / config / "runs" / model / "log_analysis.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["batch_id"] in ids:
                total += 1
                slm += r["route"] == "slm"
    assert total == len(ids) == 912, (config, model, total)
    return 100 * slm / total


def mcc_test(config):
    with open(TEST / config / "per_model.csv", encoding="utf-8") as f:
        return {r["model"]: float(r["matthews_corrcoef"]) for r in csv.DictReader(f)}


def load_test():
    out, ref = {}, {}
    ref_mcc = mcc_test("slm")
    for model, _ in MODELS:
        ref[model] = (100.0, ref_mcc[model])
        for method, thresholds in METHODS.items():
            pts = [(slm_share_test(f"{method}_{t}", model), mcc_test(f"{method}_{t}")[model]) for t in thresholds]
            out[(model, method)] = sorted(pts)
    return out, ref


def figure(series, ref, ylabel, ylim, name):
    """series: {(modelo, método): [(x, y)]}; ref: {modelo: y del SLM solo}."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
    for ax, (model, title) in zip(axes, MODELS):
        label, color, _ = APPROACH["slm"]
        ax.axhline(ref[model], color=color, ls=":", lw=1.2, label=label, zorder=1)
        ax.plot([100], [ref[model]], "*", color=color, ms=8, zorder=4)
        for method in METHODS:
            label, color, marker = APPROACH[method]
            xs, ys = zip(*series[(model, method)])
            ax.plot(xs, ys, STYLE[method], color=color, marker=marker, ms=3.5, lw=1.2, label=label, zorder=3)
        ax.set_title(title)
        ax.set_xlabel("Lotes enviados al SLM (%)")
        ax.set_xlim(-2, 104)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, name, svg=True)
    plt.close(fig)


def main():
    setup()
    full, full_ref = load_full()
    det = {k: [(x, d) for x, d, _ in v] for k, v in full.items()}
    fa = {k: [(x, f) for x, _, f in v] for k, v in full.items()}
    figure(det, {m: full_ref[m][1] for m, _ in MODELS}, "Incidentes detectados (de 216)", (100, 216),
           "sim_lineas_detectados")
    figure(fa, {m: full_ref[m][2] for m, _ in MODELS}, "Falsas alarmas", (-15, 560), "sim_lineas_fa")
    test, test_ref = load_test()
    figure(test, {m: test_ref[m][1] for m, _ in MODELS}, "MCC en los lotes de prueba", (0.25, 1.0), "sim_lineas_mcc")
    for (model, method), pts in sorted(full.items()):
        print("completo", model, method, [(round(x, 1), d, f) for x, d, f in pts])
    print("completo SLM solo", full_ref)
    for (model, method), pts in sorted(test.items()):
        print("prueba", model, method, [(round(x, 1), round(v, 2)) for x, v in pts])
    print("prueba SLM solo", test_ref)


if __name__ == "__main__":
    main()
