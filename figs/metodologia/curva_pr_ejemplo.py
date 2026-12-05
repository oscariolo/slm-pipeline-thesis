"""Figura de la sección 3 (Métricas): ejemplo de curva de precisión-recall (Ling-3.0-tiny, N = 50).

Lee eval_invalid_as_wrong/eval_report.json de Ling-3.0-tiny, el mismo informe de la tabla tab:res_n50
(4 463 lotes, lotes fallidos contados como fallos; AP 0.491). Muestra la curva con su AP y la línea
discontinua del clasificador al azar (la proporción de errores, 0.029); ejes solo con 0 y 1.

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python figs/metodologia/curva_pr_ejemplo.py [../Tesis/scripts]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resultados"))
from _estilo import GREY, OI, SCRIPTS, plt, setup  # noqa: E402

REPORT = (SCRIPTS / "analysis/batch_size_matrix/n50/hf.co-inclusionAI-Ling-3.0-tiny-GGUF-Q4_K_M"
          / "eval_invalid_as_wrong/eval_report.json")
OUT = Path(__file__).resolve().parent / "curva_pr_ejemplo.pdf"
TEXT = "#333333"


def main():
    setup()
    rep = json.loads(REPORT.read_text())
    assert rep["total_samples"] == 4463, rep["total_samples"]
    ap = rep["average_precision"]
    base = 130 / 4463
    rec, prec = rep["pr_curve"]["recall"], rep["pr_curve"]["precision"]

    fig, ax = plt.subplots(figsize=(4.7, 2.9))
    ax.fill_between(rec, prec, step="post", color=OI[0], alpha=0.12, lw=0)
    ax.plot(rec, prec, color=OI[0], lw=1.5, drawstyle="steps-post")
    ax.axhline(base, color=GREY, ls="--", lw=0.8)
    ax.text(0.01, base + 0.015, f"clasificador al azar: {base:.3f}", fontsize=7, color=TEXT, ha="left", va="bottom")
    ax.text(0.30, 0.30, f"AP = {ap:.3f}", fontsize=8, color=TEXT, ha="center", va="center")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 1], ["0", "1"])
    ax.set_yticks([0, 1], ["0", "1"])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisión")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT, bbox_inches="tight")
    print("guardado", OUT, "AP", round(ap, 3))


if __name__ == "__main__":
    main()
