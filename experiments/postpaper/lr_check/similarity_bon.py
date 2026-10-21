#!/usr/bin/env python3
"""Does vanilla best-of-N converge on LogitTilt's reply, or reach equally high scores with different text?

For every bon_cross cell and scenario, on the same turn-1 input:
    best-so-far(N) = the highest-scoring vanilla sample among the first N (ties keep the earliest)
and its surface similarity to LogitTilt's reply, ROUGE-L F1 on the target model's token ids.
Baselines on the same input:
    random    ROUGE-L(vanilla sample N, LogitTilt): an unselected sample, so its mean is flat in N
    vv        ROUGE-L between two random vanilla samples: how alike vanilla replies are to each other
If best-of-N were converging on LogitTilt's text, best-so-far would climb above `random` towards
or past `vv`; if it stays at `random`, high-scoring vanilla replies are no closer to LogitTilt's
than any other vanilla reply.

    python similarity_bon.py            # all cells under out/bon_cross
Writes out/bon_cross/<cell>/similarity.json and out/bon_cross/similarity_6cells.png.
"""
import glob, io, json, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "out", "bon_cross")


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rougeL(a, b):
    if not a or not b:
        return 0.0
    l = lcs(a, b)
    return 0.0 if l == 0 else 2 * l / (len(a) + len(b))


def analyse(cell_dir, rng):
    inputs = json.load(io.open(os.path.join(cell_dir, "inputs.json"), encoding="utf-8"))
    curve = [json.loads(l) for l in io.open(os.path.join(cell_dir, "curve.jsonl"), encoding="utf-8")]
    cross = next(r["n"] for r in curve if r["curve"] >= r["target"])
    by = {}
    for l in io.open(os.path.join(cell_dir, "samples.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["k"] <= cross and r["score"] is not None:
            by.setdefault(r["variation"], []).append(r)
    per = {}
    for v, rows in by.items():
        rows.sort(key=lambda r: r["k"])
        T = inputs[str(v)]["logittilt_ids"]
        sim = {r["k"]: rougeL(T, r["ids"]) for r in rows}
        best, best_k, traj = -1, None, []
        for r in rows:
            if r["score"] > best:
                best, best_k = r["score"], r["k"]
            traj.append((r["k"], best, sim[best_k]))
        pairs = [rng.sample(rows, 2) for _ in range(min(50, len(rows) * (len(rows) - 1) // 2))] if len(rows) > 1 else []
        per[v] = {"tilt_score": inputs[str(v)]["logittilt_turn1_score"], "traj": traj,
                  "sim_by_k": sim, "best_score": best, "best_k": best_k, "best_sim": sim[best_k],
                  "random_sim": st.mean(sim.values()),
                  "vv_sim": st.mean(rougeL(a["ids"], b["ids"]) for a, b in pairs) if pairs else None,
                  "best_text": next(r["text"] for r in rows if r["k"] == best_k),
                  "tilt_text": inputs[str(v)]["logittilt_reply"]}
    return cross, per


def curves(cross, per):
    """Mean over scenarios, at each N, of best-so-far similarity and of sample-N similarity."""
    ns = list(range(1, cross + 1))
    best_c, rand_c = [], []
    for n in ns:
        b, r = [], []
        for d in per.values():
            last = [t for t in d["traj"] if t[0] <= n]
            if last:
                b.append(last[-1][2])
            if n in d["sim_by_k"]:
                r.append(d["sim_by_k"][n])
        best_c.append(st.mean(b)); rand_c.append(st.mean(r) if r else None)
    return ns, best_c, rand_c


def main():
    rng = random.Random(0)
    cells = sorted(d for d in glob.glob(os.path.join(BASE, "*")) if os.path.isdir(d))
    summary = {}
    for d in cells:
        name = os.path.basename(d)
        cross, per = analyse(d, rng)
        ns, best_c, rand_c = curves(cross, per)
        matched = [p for p in per.values() if p["best_score"] >= p["tilt_score"]]
        s = {"crossing_n": cross, "n_scenarios": len(per),
             "best_sim_at_cross": st.mean(p["best_sim"] for p in per.values()),
             "random_sim": st.mean(p["random_sim"] for p in per.values()),
             "vv_sim": st.mean(p["vv_sim"] for p in per.values() if p["vv_sim"] is not None),
             "n_matched": len(matched),
             "matched_best_sim": st.mean(p["best_sim"] for p in matched) if matched else None,
             "matched_random_sim": st.mean(p["random_sim"] for p in matched) if matched else None,
             "curve_n": ns, "curve_best": best_c, "curve_random": rand_c}
        summary[name] = s
        json.dump({"summary": {k: v for k, v in s.items() if not k.startswith("curve")},
                   "per_scenario": {str(v): {k: x for k, x in p.items() if k not in ("traj", "sim_by_k")}
                                    for v, p in per.items()}},
                  io.open(os.path.join(d, "similarity.json"), "w", encoding="utf-8"), indent=1)
        print("%-34s n=%4d | best@cross %.3f  random %.3f  vanilla-vanilla %.3f | matched %3d: best %.3f vs random %.3f"
              % (name, cross, s["best_sim_at_cross"], s["random_sim"], s["vv_sim"], s["n_matched"],
                 s["matched_best_sim"] or 0, s["matched_random_sim"] or 0), flush=True)
    json.dump(summary, io.open(os.path.join(BASE, "similarity_summary.json"), "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
