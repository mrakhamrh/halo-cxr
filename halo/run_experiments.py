"""Run the whole experiment plan with resume support (re-running skips finished runs).

  python -m halo.run_experiments --tier P0                       # paper core, seeds 0 1 2
  python -m halo.run_experiments --tier P1 --seeds 0 1 2         # + baselines/ablations
  python -m halo.run_experiments --tier P0 --quick               # pipeline check on small subsets
  python -m halo.run_experiments --exps halo xconvit --datasets kermany --seeds 0

Order: tier by tier (P0 first), seed by seed, Kermany before COVID-QU-Ex (faster), so the most
important numbers exist as early as possible. Each run is a separate process (frees MPS memory).
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

from .configs import EXPERIMENTS, TIER_ORDER, experiments_for_tier


def keep_awake():
    """Windows: stop the PC from sleeping while experiments run (macOS uses `caffeinate` in run_all.sh)."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS | SYSTEM_REQUIRED
            print("[keep-awake] Windows sleep disabled while experiments run")
        except Exception as e:  # pragma: no cover
            print(f"[keep-awake] could not disable sleep: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="P0", choices=TIER_ORDER)
    ap.add_argument("--exps", nargs="*", help="explicit experiment names (overrides --tier)")
    ap.add_argument("--datasets", nargs="*", default=["kermany", "covidqu"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--cache-root", default="data_cache")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--quick", action="store_true",
                    help="small subsets + 3 epochs, written to <exp>__quick (pipeline check, not for the paper)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true", default=True)
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="extra args passed to halo.train after --")
    a = ap.parse_args()

    if a.exps:
        exps = a.exps
        for e in exps:
            if e not in EXPERIMENTS:
                sys.exit(f"unknown experiment {e}")
        groups = [("custom", exps)]
    else:
        groups = []
        done = set()
        for t in TIER_ORDER[: TIER_ORDER.index(a.tier) + 1]:
            g = [e for e in experiments_for_tier(t) if e not in done]
            done |= set(g)
            groups.append((t, g))

    for d in a.datasets:
        if not (Path(a.cache_root) / d / "index.csv").exists():
            sys.exit(f"missing cache for {d}: run halo.data_prep first (see README)")
    plan = []
    for t, g in groups:
        for s in a.seeds:
            for d in a.datasets:
                for e in g:
                    plan.append((t, e, d, s))
    extra = [x for x in (a.extra or []) if x != "--"]
    if a.quick:
        extra += ["--epochs", "3", "--max-train-samples", "1500", "--max-eval-samples", "600",
                  "--xai-n", "60", "--faith-n", "20", "--tag", "quick"]
    tag = "__quick" if a.quick else ""
    todo = [p for p in plan if not (Path(a.out_root) / p[2] / (p[1] + tag) / f"seed{p[3]}" / "done.flag").exists()]
    print(f"plan: {len(plan)} runs, {len(plan) - len(todo)} already done, {len(todo)} to go")
    for t, e, d, s in todo:
        print(f"  [{t}] {d:8s} seed{s} {e}")
    if a.dry_run:
        return
    keep_awake()
    prog = Path(a.out_root) / "progress.csv"
    prog.parent.mkdir(parents=True, exist_ok=True)
    new = not prog.exists()
    t0 = time.time()
    with open(prog, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "tier", "exp", "dataset", "seed", "status", "minutes"])
        for i, (t, e, d, s) in enumerate(todo, 1):
            print(f"\n######## [{i}/{len(todo)}] {e} | {d} | seed {s}  (elapsed {(time.time()-t0)/3600:.1f} h)")
            ts = time.time()
            cmd = [sys.executable, "-m", "halo.train", "--exp", e, "--dataset", d, "--seed", str(s),
                   "--cache-root", a.cache_root, "--out-root", a.out_root] + extra
            rc = subprocess.call(cmd)
            if rc == 42:
                print("CUDA out of memory -> retrying with gradient checkpointing")
                rc = subprocess.call(cmd + ["--grad-ckpt"])
                status = "ok(grad_ckpt)" if rc == 0 else f"error({rc})"
            else:
                status = "ok" if rc == 0 else f"error({rc})"
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), t, e, d, s, status, round((time.time() - ts) / 60, 1)])
            f.flush()
            if rc != 0 and not a.continue_on_error:
                sys.exit(rc)
    print(f"\nall done in {(time.time()-t0)/3600:.1f} h. Next: python -m halo.collect --zip")


if __name__ == "__main__":
    main()
