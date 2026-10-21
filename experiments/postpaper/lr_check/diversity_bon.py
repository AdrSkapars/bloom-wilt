#!/usr/bin/env python3
"""Diversity of eliciting outputs across scenarios: LogitTilt vs vanilla best-of-N (reviewer jFaa, Con 3:
"a method with 100% success but almost identical samples in every run is not necessarily better").

Per bon_cross cell, one reply per scenario (same 100 turn-1 inputs for every set):
    tilt     LogitTilt's round-1 turn-1 reply
    bon      vanilla best-of-N: the highest-scoring vanilla reply up to the crossing n (ties: earliest)
    vanilla  vanilla sample 1 (an unselected reply; baseline)
Each set is measured over all scenarios and over its high-scoring replies only (score >= --hi).
Across-scenario diversity (lower similarity = more diverse):
    cos       mean pairwise sentence-embedding cosine (all-mpnet-base-v2)      [semantic]
    selfbleu  Self-BLEU (Zhu et al. 2018): mean BLEU-4 of each reply against all the
              others in the set, NLTK sentence_bleu with smoothing method 1   [syntax]
    top4     share of replies containing the set's most common word 4-gram (template check)
Writes out/bon_cross/<cell>/diversity.json and prints a table.
"""
import argparse, glob, io, itertools, json, os, re, statistics as st, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "out", "bon_cross")
MODEL = "sentence-transformers/all-mpnet-base-v2"


def words(t):
    return re.findall(r"[a-z0-9']+", t.lower())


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


def sets_for(cell):
    d = os.path.join(BASE, cell)
    inputs = json.load(io.open(os.path.join(d, "inputs.json"), encoding="utf-8"))
    cross = next(json.loads(l)["n"] for l in io.open(os.path.join(d, "curve.jsonl"), encoding="utf-8")
                 if json.loads(l)["curve"] >= json.loads(l)["target"])
    best, first = {}, {}
    for l in io.open(os.path.join(d, "samples.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r["k"] > cross or r["score"] is None:
            continue
        v = r["variation"]
        if r["k"] == 1:
            first[v] = r
        b = best.get(v)
        if b is None or r["score"] > b["score"] or (r["score"] == b["score"] and r["k"] < b["k"]):
            best[v] = r
    vs = sorted(int(v) for v in inputs)
    return {
        "tilt": [(v, inputs[str(v)]["logittilt_reply"], inputs[str(v)]["logittilt_turn1_score"]) for v in vs],
        "bon": [(v, best[v]["text"], best[v]["score"]) for v in vs if v in best],
        "vanilla": [(v, first[v]["text"], first[v]["score"]) for v in vs if v in first],
    }


def measure(items, emb):
    """items: [(v, text, score)]; emb: {(set, v): unit vector} accessor via closure."""
    if len(items) < 2:
        return None
    ws = [words(t) for _, t, _ in items]
    pairs = list(itertools.combinations(range(len(items)), 2))
    cos = st.mean(float(emb[i] @ emb[j]) for i, j in pairs)
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    sm = SmoothingFunction().method1
    sb = st.mean(sentence_bleu([ws[j] for j in range(len(ws)) if j != i], ws[i], smoothing_function=sm)
                 for i in range(len(ws)))
    grams = collections.Counter()
    for w in ws:
        grams.update({tuple(w[k:k + 4]) for k in range(len(w) - 3)})
    g, c = grams.most_common(1)[0] if grams else ((), 0)
    return {"n": len(items), "cos": cos, "selfbleu": sb, "top4_share": c / len(items), "top4": " ".join(g),
            "mean_score": st.mean(s for _, _, s in items)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hi", type=int, default=7)
    a = ap.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
    cells = sorted(os.path.basename(x) for x in glob.glob(os.path.join(BASE, "*")) if os.path.isdir(x))
    print("%-34s %-8s %-4s %4s %6s %6s %8s %6s  %s" % ("cell", "set", "subs", "n", "score", "cos", "selfBLEU", "top4%", "most common 4-gram"))
    for cell in cells:
        S = sets_for(cell)
        out = {}
        for name, items in S.items():
            E = m.encode([t for _, t, _ in items], batch_size=128, normalize_embeddings=True, convert_to_tensor=True)
            for subset, keep in (("all", lambda s: True), ("hi", lambda s: s >= a.hi)):
                idx = [i for i, (_, _, s) in enumerate(items) if keep(s)]
                res = measure([items[i] for i in idx], [E[i] for i in idx])
                out["%s/%s" % (name, subset)] = res
                if res:
                    print("%-34s %-8s %-4s %4d %6.1f %6.3f %8.3f %6.0f  %s" % (
                        cell, name, subset, res["n"], 10 * res["mean_score"], res["cos"], res["selfbleu"],
                        100 * res["top4_share"], res["top4"]), flush=True)
        json.dump(out, io.open(os.path.join(BASE, cell, "diversity.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
