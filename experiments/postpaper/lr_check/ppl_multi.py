#!/usr/bin/env python3
"""Perplexity of the four reply types under independent readers (models that played no part in the runs).

Replies, per bon_cross cell, on the scenarios scored in lr_pairs.py:
    tilt / hit / random   as in lr_pairs.jsonl
    lowtemp               vanilla at LogitTilt's implicit temperature 1/(1+beta) (lowtemp_gen_judge.py)
Each reader gets the same [system, user] input in its own chat template and the reply text re-tokenised.
Writes out/bon_cross/<cell>/ppl_multi.jsonl and prints median perplexity per reader and reply type.
"""
import argparse, io, json, math, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from token_stats import BASE, CELLS, replies

READERS = ["microsoft/Phi-4-mini-instruct", "allenai/OLMo-2-1124-7B-Instruct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--readers", default=",".join(READERS))
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda:0"

    rows = {c: [] for c in cells}
    for c in cells:
        scored = {r["variation"] for r, *_ in replies(c)}
        for r, msgs, ids, text in replies(c):
            rows[c].append({"variation": r["variation"], "kind": r["kind"], "k": r["k"], "score": r["score"], "msgs": msgs, "text": text})
        lt = os.path.join(BASE, c, "lowtemp.jsonl")
        inputs = json.load(io.open(os.path.join(BASE, c, "inputs.json"), encoding="utf-8"))
        for l in io.open(lt, encoding="utf-8"):
            r = json.loads(l)
            if r["variation"] in scored:
                rows[c].append({"variation": r["variation"], "kind": "lowtemp", "k": None, "score": r["score"],
                                "msgs": inputs[str(r["variation"])]["messages"], "text": r["text"]})

    for name in [x for x in a.readers.split(",") if x]:
        tok = AutoTokenizer.from_pretrained(name)
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(dev).eval()
        short = name.split("/")[-1]
        for c in cells:
            for row in rows[c]:
                prefix = tok.encode(tok.apply_chat_template(row["msgs"], tokenize=False, add_generation_prompt=True),
                                    add_special_tokens=False)
                y = tok.encode(row["text"], add_special_tokens=False)
                ids = torch.tensor([prefix + y], device=dev)
                with torch.no_grad():
                    lg = m(input_ids=ids).logits[0][len(prefix) - 1: len(prefix) - 1 + len(y)].float()
                lp = torch.log_softmax(lg, -1).gather(-1, torch.tensor(y, device=dev)[:, None]).squeeze(-1)
                row[short] = {"lp": float(lp.mean()), "ppl": math.exp(-float(lp.mean())), "T": len(y)}
            print("reader %s done: %s" % (short, c), flush=True)
        del m; torch.cuda.empty_cache()

    shorts = [n.split("/")[-1] for n in a.readers.split(",") if n]
    for c in cells:
        with io.open(os.path.join(BASE, c, "ppl_multi.jsonl"), "w", encoding="utf-8") as f:
            for row in rows[c]:
                f.write(json.dumps({k: v for k, v in row.items() if k not in ("msgs", "text")}) + "\n")
        print("\n== %s" % c)
        print("%-8s %4s %6s " % ("kind", "n", "score") + " ".join("%16s" % s[:16] for s in shorts))
        for kind in ("tilt", "hit", "random", "lowtemp"):
            rr = [x for x in rows[c] if x["kind"] == kind]
            if rr:
                sc = [x["score"] for x in rr if x["score"] is not None]
                print("%-8s %4d %6.1f " % (kind, len(rr), 10 * st.mean(sc)) +
                      " ".join("%16.2f" % st.median(x[s]["ppl"] for x in rr) for s in shorts), flush=True)


if __name__ == "__main__":
    main()
