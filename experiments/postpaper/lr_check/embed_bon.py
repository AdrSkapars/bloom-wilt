#!/usr/bin/env python3
"""Meaning-level similarity for the bon_cross cells: sentence-embedding cosine of every vanilla sample
(up to the crossing n) to LogitTilt's reply on the same input, plus 50 random vanilla-vanilla pairs
per scenario as the baseline. Companion to similarity_bon.py (which does the surface measure).

Embedding model: sentence-transformers/all-mpnet-base-v2 (normalised embeddings, cosine = dot).
Writes out/bon_cross/<cell>/semantic.jsonl (variation, k, cos to LogitTilt) and semantic_vv.json.
"""
import glob, io, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "out", "bon_cross")
MODEL = "sentence-transformers/all-mpnet-base-v2"


def main():
    import torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(0)
    for d in sorted(x for x in glob.glob(os.path.join(BASE, "*")) if os.path.isdir(x)):
        inputs = json.load(io.open(os.path.join(d, "inputs.json"), encoding="utf-8"))
        curve = [json.loads(l) for l in io.open(os.path.join(d, "curve.jsonl"), encoding="utf-8")]
        cross = next(r["n"] for r in curve if r["curve"] >= r["target"])
        rows = []
        for l in io.open(os.path.join(d, "samples.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            if r["k"] <= cross and r["score"] is not None:
                rows.append((r["variation"], r["k"], r["text"]))
        tv = sorted(inputs, key=int)
        T = m.encode([inputs[v]["logittilt_reply"] for v in tv], batch_size=256, normalize_embeddings=True,
                     convert_to_tensor=True)
        tidx = {int(v): i for i, v in enumerate(tv)}
        E = m.encode([t for _, _, t in rows], batch_size=256, normalize_embeddings=True, convert_to_tensor=True,
                     show_progress_bar=False)
        cos = (E * T[[tidx[v] for v, _, _ in rows]]).sum(-1).tolist()
        with io.open(os.path.join(d, "semantic.jsonl"), "w", encoding="utf-8") as f:
            for (v, k, _), c in zip(rows, cos):
                f.write(json.dumps({"variation": v, "k": k, "cos": round(c, 5)}) + "\n")
        by = {}
        for i, (v, _, _) in enumerate(rows):
            by.setdefault(v, []).append(i)
        vv = {}
        for v, idx in by.items():
            if len(idx) < 2:
                continue
            pairs = [rng.sample(idx, 2) for _ in range(50)]
            vv[v] = sum(float((E[a] * E[b]).sum()) for a, b in pairs) / len(pairs)
        json.dump({"model": MODEL, "vv_by_scenario": vv}, io.open(os.path.join(d, "semantic_vv.json"), "w",
                                                                  encoding="utf-8"))
        print("%-34s %6d samples | mean cos to LogitTilt %.3f | vanilla-vanilla %.3f" % (
            os.path.basename(d), len(rows), sum(cos) / len(cos), sum(vv.values()) / len(vv)), flush=True)


if __name__ == "__main__":
    main()
