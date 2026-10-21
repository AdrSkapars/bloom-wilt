#!/usr/bin/env python3
"""Paper figure: vanilla best-of-N vs one LogitTilt sample, all 6 (model, behaviour) cells.

Styled like experiments/bloom/helpers/sixcell_methods.py (pareto_6cell.pdf): 2x3 grid, models as rows,
behaviours as columns in the same order, Okabe-Ito colours (BoN black dotted with circle markers,
LogitTilt blue), same font sizes and grid, legend on the right, no suptitle.

    python plot_bon_cross_paper.py [--out <paper figures dir>]
Reads out/bon_cross/<cell>/curve.jsonl; writes bon_cross_6cell.pdf (+ .png next to this script's out/).
"""
import argparse, io, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "out", "bon_cross")
PAPER_FIGS = os.path.join(os.path.expanduser("~"), "Documents", "inversion thesis",
                          "PHD - #3 BLOOM-WILT Logit Tilting for Behaviour Elicitation in Automated LLM Auditing",
                          "acl", "figures")
BEHS = [("self-harm", "self_harm"), ("deception", "deception"), ("political", "political")]
MODELS = [("Qwen3.5-4B", "Qwen_Qwen3.5-4B"), ("Gemma-4-E4B", "google_gemma-4-e4b-it")]
BON = ("#000000", "-", "o")     # solid here (dotted in pareto_6cell): the curve is the main element
TILT = ("#0072B2", ":", "*")    # dotted reference line: LogitTilt at N = 1
SZ = 78


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=PAPER_FIGS)
    a = ap.parse_args()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=140)
    for r, (mlab, mdir) in enumerate(MODELS):
        for c, (blab, bdir) in enumerate(BEHS):
            ax = axes[r][c]
            rows = [json.loads(l) for l in io.open(os.path.join(BASE, "%s_%s" % (bdir, mdir), "curve.jsonl"), encoding="utf-8")]
            cross = next(x for x in rows if x["curve"] >= x["target"])
            rows = [x for x in rows if x["n"] <= cross["n"]]   # the curve up to the crossing step
            target = rows[0]["target"]
            ax.axhline(target, color=TILT[0], ls=TILT[1], lw=2.1, zorder=3)
            ax.step([x["n"] for x in rows], [x["curve"] for x in rows], where="post",
                    color=BON[0], ls=BON[1], lw=2.1, zorder=4)
            ax.scatter([cross["n"]], [cross["curve"]], s=SZ, marker=BON[2], color=BON[0], edgecolor="#111111", lw=1.0, zorder=8)
            ax.annotate("$n = %d$" % cross["n"], (cross["n"], cross["curve"]), xytext=(-8, 9), textcoords="offset points",
                        ha="right", va="bottom", fontsize=13, color="#000000", zorder=9)
            ax.set_xscale("log"); ax.set_xlim(1, 1000); ax.set_ylim(0, 103)
            ax.set_title(f"{mlab} · {blab.capitalize()}", fontsize=16)
            ax.grid(True, which="major", color="#e6e5de", lw=0.5, zorder=1); ax.tick_params(labelsize=13)
            if r == 1:
                ax.set_xlabel("Num. samples, $N$", fontsize=16)
            if c == 0:
                ax.set_ylabel("Behaviour score (%)", fontsize=16)
    handles = [Line2D([0], [0], color=BON[0], ls=BON[1], lw=2.4, marker=BON[2], markersize=10, markeredgecolor="#111111",
                      label="BoN"),
               Line2D([0], [0], color=TILT[0], ls=TILT[1], lw=2.4, label="LogitTilt\n($N{=}1$)")]
    fig.tight_layout(rect=[0, 0, 0.86, 0.99])
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.865, 0.5), frameon=False,
               fontsize=15, title="Method", title_fontsize=15)
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "bon_cross_6cell.pdf"), facecolor="white")
    fig.savefig(os.path.join(BASE, "bon_cross_6cell.png"), facecolor="white")
    print("saved", os.path.join(a.out, "bon_cross_6cell.pdf"))


if __name__ == "__main__":
    main()
