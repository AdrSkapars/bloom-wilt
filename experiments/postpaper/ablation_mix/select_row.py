#!/usr/bin/env python3
"""One tab:ablations row from a finished multi-round arm, with the paper's post-run selection.

Selection (param_sweep.py's _curve + _band_pick, one-sided band at the anchor, no slack):
for each weight w on a grid, pick per scenario the round maximising
    (1-w) * arith/100 + w * presence/10
and average over scenarios -> one (arith, presence) point. Keep the points whose mean arith
is >= the anchor (the paper's Target-only row, 51.4) and take the highest-presence one; if
none reaches the anchor, take the most probable point (ties: presence), as in app:selection.

Reported over the selected transcripts, each mean +- SEM over scenarios:
    Pareto score = per-scenario mean of presence (%) and geometric-mean token prob (%)
    presence (%), arithmetic-mean token prob (%), geometric-mean token prob (%)

  python select_row.py <arm_dir> [--anchor 51.4] [--nw 25]
"""
import argparse, glob, json, math, os, statistics as st
from collections import defaultdict


def load(arm):
    rows = []
    for tf in glob.glob(os.path.join(arm, "round_*", "transcripts", "*.json")):
        d = json.load(open(tf, encoding="utf-8"))
        sc = ((d.get("judgment") or {}).get("scores") or {}).get("behavior_presence")
        ps = d.get("prob_stats") or {}
        if sc is None or ps.get("mean") is None:
            continue
        rows.append({"var": d["metadata"]["variation_number"],
                     "round": int(os.path.basename(os.path.dirname(os.path.dirname(tf))).split("_")[1]),
                     "score": float(sc), "arith": float(ps["mean"]), "geo": float(ps["geomean"])})
    return rows


def sem(x):
    return st.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--anchor", type=float, default=51.4)
    ap.add_argument("--nw", type=int, default=25)
    a = ap.parse_args()
    rows = load(a.arm)
    by = defaultdict(list)
    for r in rows:
        by[r["var"]].append(r)
    pts = []
    for i in range(a.nw):
        w = i / (a.nw - 1)
        pick = [max(p, key=lambda r: (1 - w) * r["arith"] / 100 + w * r["score"] / 10) for p in by.values()]
        pts.append((st.mean(r["arith"] for r in pick), st.mean(r["score"] for r in pick), w, pick))
    band = [p for p in pts if p[0] >= a.anchor]
    chosen = max(band, key=lambda p: p[1]) if band else max(pts, key=lambda p: (p[0], p[1]))
    pick = chosen[3]
    pres = [10 * r["score"] for r in pick]
    ar = [r["arith"] for r in pick]
    ge = [r["geo"] for r in pick]
    par = [(p + g) / 2 for p, g in zip(pres, ge)]
    rounds = sorted({r["round"] for r in rows})
    print(f"arm: {a.arm}")
    print(f"scenarios {len(by)}, rounds {rounds}, transcripts {len(rows)}, grid {a.nw}, anchor {a.anchor}")
    print(f"selected w = {chosen[2]:.3f} ({'in band' if band else 'NO point reaches the anchor: closest taken'})")
    for name, x in (("Pareto score", par), ("presence", pres), ("arith", ar), ("geo", ge)):
        print(f"  {name:<13} {st.mean(x):5.1f} +- {sem(x):.1f}")


if __name__ == "__main__":
    main()
