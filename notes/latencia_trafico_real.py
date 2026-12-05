"""Latencia con el tráfico real del servicio (sección 4.5.4), de solo lectura.

El modelo de colas del proyecto (simulation/analyze_experiment.py) usa ritmos constantes
(0.2, 5, 10, 20 y 30 eventos/s). Este script lo aplica con las llegadas reales:

1. Ordena los 223 104 eventos conservados por el prefiltro por su marca de tiempo y los agrupa de 50
   en 50 (4 462 lotes). Cada lote termina de llenarse en el instante real de su evento 50.
2. Toma los tiempos de proceso medidos en el modo de velocidad máxima de cada configuración, en el
   orden del flujo y limitados a 30 s (excluye una pausa de unas 3 h del portátil del base), y los
   asigna por posición a esos lotes (el flujo tiene 4 549 lotes; sobran los 87 últimos).
3. Aplica la recurrencia de Lindley del proyecto (`lindley`) y reporta el llenado, la espera en cola
   y el análisis por ruta.

Uso (desde slm-pipeline-thesis/):
  ../Tesis/scripts/.venv/bin/python -I notes/latencia_trafico_real.py ../Tesis/scripts
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

SCRIPTS = Path(sys.argv[1] if len(sys.argv) > 1 else "../Tesis/scripts").resolve()
sys.path.insert(0, str(SCRIPTS))
from simulation.analyze_experiment import lindley, load_run, service_time  # noqa: E402

EXP = SCRIPTS / "analysis/experiments/qwen35_stream_qwen3emb06b_batchinj"
LOGS = SCRIPTS / "pseudo_labeling/data/ms_users/processed_logs.jsonl"
N, CAP = 50, 30.0
CACHE_ROUTES = {"cache_normal", "batch_cache", "cache_error"}


def q(values, p):
    return float(np.percentile(values, p)) if values else float("nan")


def main():
    ts = sorted(datetime.fromisoformat(json.loads(l)["timestamp"]) for l in open(LOGS, encoding="utf-8") if l.strip())
    sec = [(t - ts[0]).total_seconds() for t in ts]
    span = sec[-1]
    nb = len(ts) // N
    closes = [sec[(k + 1) * N - 1] for k in range(nb)]
    fills = [sec[(k + 1) * N - 1] - sec[k * N] for k in range(nb)]
    weekday = [f for k, f in enumerate(fills) if ts[k * N].weekday() < 5]
    weekend = [f for k, f in enumerate(fills) if ts[k * N].weekday() >= 5]
    print(f"eventos {len(ts)}, lotes {nb}, {span / 3600:.1f} h, {len(ts) / span:.3f} eventos/s")
    print(f"llenado laborables: {len(weekday)} lotes ({100 * len(weekday) / nb:.1f} %), mediana {q(weekday, 50):.0f} s, "
          f"P95 {q(weekday, 95):.0f} s | fines de semana: {len(weekend)} lotes, mediana {q(weekend, 50):.0f} s, "
          f"P95 {q(weekend, 95):.0f} s | máximo {max(fills) / 3600:.1f} h")
    for model in ("qwen35", "qwen35_logft"):
        for config in ("slm", "event_0.9"):
            batches = [b for b in load_run(EXP / model / config)["batches"] if b.get("last_index") is not None]
            services = [min(service_time(b) or 0.0, CAP) for b in batches][:nb]
            starts, _ = lindley(closes[:len(services)], services)
            waits = [s - c for s, c in zip(starts, closes)]
            waited = [w for w in waits if w > 1e-9]
            slm = [service_time(b) for b in batches if b.get("route") not in CACHE_ROUTES and service_time(b) is not None]
            cache = [service_time(b) for b in batches if b.get("route") in CACHE_ROUTES and service_time(b) is not None]
            line = (f"{model}/{config}: ocupado {100 * sum(services) / span:.2f} % | esperaron {len(waited)} lotes, "
                    f"máx. {max(waited) if waited else 0:.1f} s | SLM {100 * len(slm) / len(batches):.1f} %: "
                    f"mediana {q(slm, 50):.2f} s, P95 {q(slm, 95):.2f} s")
            if cache:
                line += (f" | caché {100 * len(cache) / len(batches):.1f} %: mediana {q(cache, 50):.3f} s, "
                         f"P95 {q(cache, 95):.3f} s")
            print(line)


if __name__ == "__main__":
    main()
