"""Stage 44 — Task C (Earth-directed CME classification) + the missing section-8 metrics.

Pre-registered by DEC-068. Reads the CDAW catalogue, the OMNI series and the AIA
daily summary; writes ``results/exp_31_earth_directed/``. The second half renders
classification accuracy/confusion (stage 15) and CME median absolute error (stage 16)
from predictions already on disk — no model is re-fitted there.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vssc_sw.config import paths  # noqa: E402
from vssc_sw.v2.earth_directed import (  # noqa: E402
    build_earth_directed_table,
    dump_strict,
    earth_directed_markdown,
    occurrence_confusion,
    parameter_medae,
    run_earth_directed,
    supplement_markdown,
)


def main():
    P = paths()
    exp = P["results"] / "exp_31_earth_directed"
    exp.mkdir(parents=True, exist_ok=True)
    print("=" * 70, flush=True)
    print("STAGE 44 — Task C: Earth-directed CME classification (DEC-068)", flush=True)
    print("=" * 70, flush=True)

    table, forecast_cols, nowcast_cols = build_earth_directed_table(P)
    print(f"[table] events={len(table)} forecast_features={len(forecast_cols)} "
          f"nowcast_features={len(nowcast_cols)}", flush=True)
    table.to_parquet(P["processed"] / "v2" / "earth_directed_table.parquet", index=False)

    res = run_earth_directed(table, forecast_cols, nowcast_cols, exp)
    dump_strict(res, exp / "earth_directed.json")
    (exp / "earth_directed_table.md").write_text(earth_directed_markdown(res),
                                                 encoding="utf-8")

    # --- section-8 supplement: read saved predictions only -------------------------
    occ_path = P["results"] / "exp_04_cme_occurrence" / "occurrence.json"
    occ = occurrence_confusion(json.loads(occ_path.read_text(encoding="utf-8")))
    med = parameter_medae(P["results"] / "exp_05_cme_parameters")
    if not med:
        raise RuntimeError("no saved stage-16 test predictions found")
    dump_strict({"occurrence_accuracy_confusion": occ, "parameter_medae": med},
                exp / "supplement_metrics.json")
    (exp / "supplement_table.md").write_text(supplement_markdown(occ, med),
                                             encoding="utf-8")

    n_occ = sum(len(v) for d in occ.values() for v in d.values())
    print(f"\n[supplement] occurrence rows={n_occ} medae rows={len(med)}", flush=True)
    print("STAGE 44 OK", flush=True)


if __name__ == "__main__":
    main()
