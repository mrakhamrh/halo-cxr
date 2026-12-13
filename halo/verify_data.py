"""Make sure the Kermany cache uses the patient-level (grouped) split before anything is trained.

If data_cache/kermany was built with the leaky official split (older version of this code), the
cache is deleted (it is rebuilt automatically by run_all.sh) and any Kermany runs trained on it are
MOVED (not deleted) to runs_old_leaky_split/ so they can never be mixed into the paper tables.

  python -m halo.verify_data
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default="data_cache")
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args(argv)
    cache = Path(a.cache_root) / "kermany"
    rep = cache / "prep_report.json"
    if not rep.exists():
        print("[verify] Kermany cache not built yet -> will be built with the patient-level split")
        return
    r = json.loads(rep.read_text())
    leak = int(r.get("patient_overlap_train_test", 0) or 0) + int(r.get("patient_overlap_train_val", 0) or 0)
    if r.get("split_mode") == "grouped" and leak == 0:
        n = r.get("counts", {}).get("test", {})
        print(f"[verify] Kermany cache OK: patient-level split, 0 shared patients, test = {sum(n.values())} images")
        return
    print(f"[verify] Kermany cache uses split_mode={r.get('split_mode')} with {leak} shared patient IDs -> fixing")
    shutil.rmtree(cache)
    print(f"[verify] deleted {cache} (it will be rebuilt with --kermany-split grouped)")
    old = Path(a.runs) / "kermany"
    if old.exists():
        dst = Path(a.runs + "_old_leaky_split") / time.strftime("%Y%m%d_%H%M") / "kermany"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), str(dst))
        print(f"[verify] moved old Kermany runs to {dst} (excluded from results)")
    cq = Path(a.runs) / "covidqu"
    done = list(cq.glob("*/seed*/done.flag")) if cq.exists() else []
    if done:
        print(f"[verify] NOTE: {len(done)} finished COVID-QU-Ex run(s) evaluated cross-dataset on the OLD Kermany test "
              f"set. Their in-domain results are fine; only their cross-dataset numbers are outdated. "
              f"Recompute with: python -m halo.recross")


if __name__ == "__main__":
    main()
