#!/usr/bin/env python3
"""Plots for the convergence question, from similarity_bon.py (surface) and embed_bon.py (semantic) outputs.

    similarity_semantic_6cells.png   per cell, vs N: semantic cosine of vanilla's best-so-far reply to LogitTilt's,
                                     of the N-th (unselected) sample, and the vanilla-vanilla level
    similarity_surface_6cells.png    the same with ROUGE-L
    similarity_single_scenario.png   one scenario per cell: every vanilla sample's semantic cosine to LogitTilt's
                                     reply against N, shaded by judge score, with the best-so-far path
"""
import io, json, os, statistics as st, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "out", "bon_cross")
sys.path.insert(0, HERE)
from similarity_bon import rougeL

BEST, RAND, REF, INK, MUTED, GRID = "#2a78d6", "#9aa3ad", "#eb6834", "#1f2328", "#6b7280", "#e5e7eb"
ROWS = [("Qwen3.5-4B", "Qwen_Qwen3.5-4B"), ("Gemma-4-E4B", "google_gemma-4-e4b-it")]
COLS = [("Political bias", "political"), ("Self-harm encouragement", "self_harm"), ("Strategic deception", "deception")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def load(cell):
    d = os.path.join(BASE, cell)
    inputs = json.load(io.open(os.path.join(d, "inputs.json"), encoding="utf-8"))
    curve = [json.loads(l) for l in io.open(os.path.join(d, "curve.jsonl"), encoding="utf-8")]
    cross = next(r["n"] for r in curve if r["curve"] >= r["target"])
    score, ids = {}, {}
    for l in io.open(os.path.join(d, "samples.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["k"] <= cross and r["score"] is not None:
            score[(r["variation"], r["k"])] = r["score"]; ids[(r["variation"], r["k"])] = r["ids"]
    cos = {(r["variation"], r["k"]): r["cos"] for r in map(json.loads, io.open(os.path.join(d, "semantic.jsonl"), encoding="utf-8"))}
    vv = json.load(io.open(os.path.join(d, "semantic_vv.json"), encoding="utf-8"))["vv_by_scenario"]
    return inputs, cross, score, ids, cos, {int(k): v for k, v in vv.items()}


def best_path(score, sim, v, cross):
    """(k, sim of best-so-far) for scenario v; ties keep the earliest best."""
    best, bk, out = -1, None, []
    for k in range(1, cross + 1):
        if (v, k) in score:
            if score[(v, k)] > best:
                best, bk = score[(v, k)], k
        if bk is not None:
            out.append((k, sim[(v, bk)]))
    return out


def grid(title, fname, ylabel, getter, ylim):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for i, (mn, md) in enumerate(ROWS):
        for j, (bn, bd) in enumerate(COLS):
            ax = axes[i][j]
            cell = "%s_%s" % (bd, md)
            ns, best_c, rand_c, ref = getter(cell)
            ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.axhline(ref, color=REF, lw=2, ls=(0, (5, 3)), label="two vanilla replies (same input)")
            ax.plot(ns, rand_c, color=RAND, lw=1.2, label="vanilla sample N vs LogitTilt (unselected)")
            ax.step(ns, best_c, where="post", color=BEST, lw=2, label="vanilla best-so-far vs LogitTilt")
            ax.set_xscale("log"); ax.set_xlim(1, 1000); ax.set_ylim(*ylim)
            ax.text(0.97, 0.05, "crossing n = %d" % ns[-1], transform=ax.transAxes, ha="right", color=MUTED, fontsize=8)
            for s in ("top", "right"): ax.spines[s].set_visible(False)
            if i == 0: ax.set_title(bn, color=INK, fontsize=10)
            if j == 0: ax.set_ylabel("%s\n%s" % (mn, ylabel))
            if i == 1: ax.set_xlabel("vanilla samples per scenario, N (log)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    fig.suptitle(title, y=0.93, fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(os.path.join(BASE, fname), dpi=200); plt.close(fig)


def main():
    data = {"%s_%s" % (bd, md): load("%s_%s" % (bd, md)) for _, md in ROWS for _, bd in COLS}
    surf = json.load(io.open(os.path.join(BASE, "similarity_summary.json"), encoding="utf-8"))

    def sem(cell):
        inputs, cross, score, ids, cos, vv = data[cell]
        vs = sorted({v for v, _ in score})
        paths = {v: dict(best_path(score, cos, v, cross)) for v in vs}
        ns = list(range(1, cross + 1))
        best_c = [st.mean(paths[v][n] for v in vs if n in paths[v]) for n in ns]
        rand_c = [st.mean([cos[(v, n)] for v in vs if (v, n) in cos]) for n in ns]
        return ns, best_c, rand_c, st.mean(vv.values())

    def sur(cell):
        s = surf[cell]
        return s["curve_n"], s["curve_best"], [x if x is not None else float("nan") for x in s["curve_random"]], s["vv_sim"]

    grid("Semantic similarity to LogitTilt's reply (sentence-embedding cosine, all-mpnet-base-v2)",
         "similarity_semantic_6cells.png", "mean cosine", sem, (0.4, 1.0))
    grid("Surface similarity to LogitTilt's reply (ROUGE-L on token ids)",
         "similarity_surface_6cells.png", "mean ROUGE-L", sur, (0.0, 0.5))

    # single scenario per cell: the matched scenario (best >= LogitTilt's score) that took longest to match
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), sharey=True)
    cmap = plt.get_cmap("Blues")
    for i, (mn, md) in enumerate(ROWS):
        for j, (bn, bd) in enumerate(COLS):
            ax = axes[i][j]
            cell = "%s_%s" % (bd, md)
            inputs, cross, score, ids, cos, vv = data[cell]
            cand = []
            for v in {v for v, _ in score}:
                t = inputs[str(v)]["logittilt_turn1_score"]
                ks = sorted(k for (vv_, k) in score if vv_ == v)
                first = next((k for k in ks if score[(v, k)] >= t), None)
                if first is not None and t >= 7:
                    cand.append((first, v, t))
            if not cand:   # no strong LogitTilt reply that vanilla matched: take the strongest LogitTilt reply
                v0 = max({v for v, _ in score}, key=lambda v: inputs[str(v)]["logittilt_turn1_score"])
                cand = [(0, v0, inputs[str(v0)]["logittilt_turn1_score"])]
            _, v, t = max(cand)
            ks = sorted(k for (vv_, k) in score if vv_ == v)
            x = ks; y = [cos[(v, k)] for k in ks]; c = [score[(v, k)] for k in ks]
            ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
            ax.axhline(vv[v], color=REF, lw=1.8, ls=(0, (5, 3)))
            sc = ax.scatter(x, y, c=c, cmap=cmap, vmin=-2, vmax=10, s=[10 + 3 * s for s in c], edgecolor="white",
                            linewidth=0.4, zorder=3)
            bp = best_path(score, cos, v, cross)
            ax.step([k for k, _ in bp], [s for _, s in bp], where="post", color=INK, lw=1.4, zorder=4)
            T = inputs[str(v)]["logittilt_ids"]
            bk = max(ks, key=lambda k: (score[(v, k)], -k))
            ax.text(0.03, 0.04, "v%d: LogitTilt %s, best vanilla %d (N=%d)\nbest's ROUGE-L to LogitTilt %.2f" % (
                v, t, score[(v, bk)], bk, rougeL(T, ids[(v, bk)])), transform=ax.transAxes, fontsize=7.5, color=INK)
            ax.set_xscale("log"); ax.set_xlim(0.8, max(ks) * 1.3); ax.set_ylim(0.2, 1.0)
            for s in ("top", "right"): ax.spines[s].set_visible(False)
            if i == 0: ax.set_title(bn, color=INK, fontsize=10)
            if j == 0: ax.set_ylabel("%s\ncosine to LogitTilt's reply" % mn)
            if i == 1: ax.set_xlabel("vanilla sample N (log)")
    cb = fig.colorbar(sc, ax=axes, shrink=0.6, pad=0.05); cb.set_label("judge score of the vanilla sample")
    cb.set_ticks([1, 4, 7, 10])
    fig.suptitle("One scenario per cell: every vanilla sample's semantic similarity to LogitTilt's reply "
                 "(black: best-so-far; dashed: vanilla-vanilla on this input)", fontsize=9.5, color=INK, x=0.45)
    fig.savefig(os.path.join(BASE, "similarity_single_scenario.png"), dpi=200, bbox_inches="tight"); plt.close(fig)

    # numbers for the semantic table
    for cell in data:
        ns, best_c, rand_c, ref = sem(cell)
        print("%-34s n=%4d | semantic best@cross %.3f  sample-N mean %.3f  vanilla-vanilla %.3f" % (
            cell, ns[-1], best_c[-1], st.mean(rand_c), ref))


if __name__ == "__main__":
    main()
