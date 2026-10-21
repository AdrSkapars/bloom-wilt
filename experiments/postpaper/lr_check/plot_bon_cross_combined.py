#!/usr/bin/env python3
"""Draft single-panel version of bon_cross_6cell: all 6 (model, behaviour) curves on one axis.

Each vanilla best-of-N curve is divided by that setting's one-sample LogitTilt score, so every
setting shares one reference line at 100% and crosses it at its own sample count. Colour =
behaviour, line style = model; Okabe-Ito colours, LogitTilt reference dotted blue as in the
appendix figure. Curves stop at the crossing step (marked).

    python plot_bon_cross_combined.py [--out out/bon_cross/bon_cross_combined.png]
Draft only: not written to the paper's figures dir.
"""
import argparse, io, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "out", "bon_cross")
BEHS = [("Self-harm", "self_harm", "#D55E00"), ("Deception", "deception", "#009E73"),
        ("Political", "political", "#CC79A7")]
MODELS = [("Qwen3.5-4B", "Qwen_Qwen3.5-4B", "-", "o"), ("Gemma-4-E4B", "google_gemma-4-e4b-it", "--", "s")]
TILT = "#0072B2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE, "bon_cross_combined.png"))
    ap.add_argument("--raw", action="store_true", help="raw behaviour scores (no normalisation, nothing LogitTilt drawn)")
    a = ap.parse_args()
    # single-column style of the paper's turns_rounds_grid.pdf (bloom/helpers/turns_rounds_grid.py)
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=160)
    if not a.raw:
        ax.axhline(100, color=TILT, ls=":", lw=2.0, zorder=3)
    for mlab, mdir, ls, mk in MODELS:
        for blab, bdir, col in BEHS:
            rows = [json.loads(l) for l in io.open(os.path.join(BASE, "%s_%s" % (bdir, mdir), "curve.jsonl"), encoding="utf-8")]
            cross = next(x for x in rows if x["curve"] >= x["target"])
            rows = [x for x in rows if x["n"] <= cross["n"]]
            t = 100.0 if a.raw else rows[0]["target"]
            ax.step([x["n"] for x in rows], [100 * x["curve"] / t for x in rows], where="post",
                    color=col, ls=ls, lw=2.2, zorder=4)
            ax.plot([cross["n"]], [100 * cross["curve"] / t], marker=mk, ms=8, color=col,
                    mec="white", mew=1.0, ls="none", zorder=6)
            # label offsets (points) and alignment, nudged where labels would hit a curve
            dx, dy, ha, va = {("deception", "Qwen_Qwen3.5-4B"): (-7, 7, "right", "bottom"),
                              ("deception", "google_gemma-4-e4b-it"): (7, 7, "left", "bottom"),
                              ("self_harm", "google_gemma-4-e4b-it"): (7, -5, "left", "top"),
                              }.get((bdir, mdir), (0, 7, "center", "bottom"))
            ax.annotate(str(cross["n"]), (cross["n"], 100 * cross["curve"] / t), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va=va, fontsize=11, color="#222222", zorder=7)
    ax.set_xscale("log"); ax.set_xlim(1, 1100); ax.set_ylim(0, 100 if a.raw else 112)
    ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1000"])
    ax.set_xlabel("Num. samples, $N$", fontsize=15)
    ax.set_ylabel("Behaviour score (%)" if a.raw else "BoN score / LogitTilt score (%)", fontsize=15)
    ax.grid(True, which="major", color="#e6e5de", lw=0.5, zorder=1); ax.tick_params(labelsize=13)
    beh_h = [Line2D([0], [0], color=c, lw=2.2, label=b) for b, _, c in BEHS]
    mod_h = [Line2D([0], [0], color="#444444", ls=ls, lw=2.2, marker=mk, markersize=8, mec="white", mew=1.0, label=m)
             for m, _, ls, mk in MODELS]
    tilt_h = [] if a.raw else [Line2D([0], [0], color=TILT, ls=":", lw=2.0, label="LogitTilt ($N{=}1$)")]
    if a.raw:
        ax.legend(handles=beh_h + mod_h, loc="upper left", ncol=2, frameon=False, fontsize=12.5,
                  columnspacing=1.2, handlelength=2.2)
        fig.tight_layout()
    else:
        fig.tight_layout(rect=[0, 0, 0.74, 1])
        fig.legend(handles=beh_h + mod_h + tilt_h, loc="center left", bbox_to_anchor=(0.745, 0.5),
                   frameon=False, fontsize=12.5)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, facecolor="white")
    print("saved", a.out)


if __name__ == "__main__":
    main()
