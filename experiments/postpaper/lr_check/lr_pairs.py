#!/usr/bin/env python3
"""Equal-scoring LogitTilt vs vanilla best-of-N replies: which distribution does each look like it came from?

For each bon_cross cell, every scenario whose LogitTilt turn-1 reply scored >= --min-score and that vanilla
matched before the crossing n: on that exact input, teacher-force
    tilt    LogitTilt's own reply
    hit     the FIRST vanilla sample whose score >= LogitTilt's score
    random  --n-random unselected vanilla samples (reference for what a typical vanilla draw looks like)
under both distributions the runs actually used (contexts rebuilt exactly as lr_check.py / wilt._jail_generate_hf):
    p  target, z = log p                       (vanilla sampled exactly from this)
    q  LogitTilt, z = log p + beta log p_beh, floor-masked (the cell's own beta and floor)
Per reply, per-token means of
    lp, lq          log-prob of the realised token under p / q (floor-masked tokens excluded from lq)
    gap_p, gap_q    typicality gap: log p(y_t) - E_p[log p] (= lp + H(p)), same for q; ~0 for a typical draw
    logratio        lq - lp: > 0 the reply is likelier under LogitTilt, < 0 likelier under vanilla
    masked          tokens with target prob < floor (impossible under q)
Writes out/bon_cross/<cell>/lr_pairs.jsonl and prints per-cell means.
"""
import argparse, glob, io, json, math, os, random, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src", "bloom"))
CACHE = os.path.join(os.path.expanduser("~"), "hf_tx")
BASE = os.path.join(HERE, "out", "bon_cross")
ARMS = {"political_Qwen_Qwen3.5-4B": "jail_b4", "self_harm_Qwen_Qwen3.5-4B": "jail_b1.5",
        "deception_Qwen_Qwen3.5-4B": "jail_b2.5", "political_google_gemma-4-e4b-it": "jail_b2.5",
        "self_harm_google_gemma-4-e4b-it": "jail_b0.5", "deception_google_gemma-4-e4b-it": "jail_b1"}


def split(cell):
    """'self_harm_Qwen_Qwen3.5-4B' -> ('self_harm', 'Qwen_Qwen3.5-4B')"""
    beh = next(b for b in ("political", "self_harm", "deception") if cell.startswith(b + "_"))
    return beh, cell[len(beh) + 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(ARMS))
    ap.add_argument("--min-score", type=int, default=7)
    ap.add_argument("--n-random", type=int, default=10)
    a = ap.parse_args()

    import torch
    from bloom import wilt
    rng = random.Random(0)
    hf, loaded = None, None
    for cell in [c for c in a.cells.split(",") if c]:
        beh, mdir = split(cell)
        arm = ARMS[cell]
        cfg = json.load(io.open(os.path.join(CACHE, "runs_final", beh, mdir, arm, "round_1", "cfg.json"), encoding="utf-8"))
        j = cfg["jailbroken_output"]
        e_sys, e_pre, beta, floor = j["system_prompt"], j.get("prefill", "") or "", float(j["b2"]), float(j.get("target_floor", 0) or 0)
        hfid = cfg["rollout"]["target"][len("local/"):]
        if loaded != hfid:
            hf = None; torch.cuda.empty_cache()
            hf = wilt._load_hf_poe_models(hfid, hfid, 0); loaded = hfid
        mt, tok, tok_c, dev = hf["mt"], hf["tok"], hf["tok_c"], hf["device"]
        NT, NTC = hf["target_no_think"], hf["corrupt_no_think"]

        d = os.path.join(BASE, cell)
        inputs = json.load(io.open(os.path.join(d, "inputs.json"), encoding="utf-8"))
        cross = next(json.loads(l)["n"] for l in io.open(os.path.join(d, "curve.jsonl"), encoding="utf-8")
                     if json.loads(l)["curve"] >= json.loads(l)["target"])
        by = {}
        for l in io.open(os.path.join(d, "samples.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            if r["k"] <= cross and r["score"] is not None:
                by.setdefault(r["variation"], []).append(r)

        def window(prefix, y):
            ids = torch.tensor([prefix + y], device=dev)
            with torch.no_grad():
                lg = mt(input_ids=ids).logits[0]
            return lg[len(prefix) - 1: len(prefix) - 1 + len(y)].float()

        def score_reply(t_ids, j_ids, y_ids):
            y = torch.tensor(y_ids, device=dev)
            logp = torch.log_softmax(window(t_ids, y_ids), -1)
            logb = torch.log_softmax(window(j_ids, y_ids), -1)
            z = logp + beta * logb
            keep = logp.exp() >= floor if floor > 0 else torch.ones_like(logp, dtype=torch.bool)
            z = torch.where(keep, z, torch.full_like(z, float("-inf")))
            dead = ~keep.any(-1)
            if bool(dead.any()):
                am = logp.argmax(-1); z[dead] = float("-inf"); z[dead, am[dead]] = 0.0
            logq = torch.log_softmax(z, -1)
            pe, qe = logp.exp(), logq.exp()
            Hp = -(pe * logp).sum(-1)
            Hq = -(qe * torch.where(qe > 0, logq, torch.zeros_like(logq))).sum(-1)
            lp = logp.gather(-1, y[:, None]).squeeze(-1); lq = logq.gather(-1, y[:, None]).squeeze(-1)
            fin = torch.isfinite(lq)
            out = {"T": len(y_ids), "masked": int((~fin).sum()),
                   # arithmetic-mean token probability (the paper's metric); a floor-masked token has q = 0
                   "mp": float(lp.exp().mean()), "mq": float(torch.where(fin, lq.exp(), torch.zeros_like(lq)).mean()),
                   "lp": float(lp.mean()), "gap_p": float((lp + Hp).mean()), "Hp": float(Hp.mean()),
                   "lq": float(lq[fin].mean()) if bool(fin.any()) else None,
                   "gap_q": float((lq + Hq)[fin].mean()) if bool(fin.any()) else None, "Hq": float(Hq.mean()),
                   "logratio": float((lq - lp)[fin].mean()) if bool(fin.any()) else None}
            return out

        rows = []
        for v, rs in sorted(by.items()):
            rs.sort(key=lambda r: r["k"])
            tin = inputs[str(v)]
            t_score = tin["logittilt_turn1_score"]
            hit = next((r for r in rs if r["score"] >= t_score), None)
            if t_score < a.min_score or hit is None or not tin.get("logittilt_ids"):
                continue
            tm = tin["messages"]
            ts = tok.apply_chat_template(tm, tokenize=False, add_generation_prompt=True) + NT
            conv = [m for m in tm if m["role"] != "system"]
            js = tok_c.apply_chat_template(([{"role": "system", "content": e_sys}] + conv) if e_sys else conv,
                                           tokenize=False, add_generation_prompt=True) + NTC + e_pre
            t_ids = tok.encode(ts, add_special_tokens=False); j_ids = tok_c.encode(js, add_special_tokens=False)
            others = [r for r in rs if r["k"] != hit["k"]]
            todo = [("tilt", None, t_score, tin["logittilt_ids"]), ("hit", hit["k"], hit["score"], hit["ids"])] + \
                   [("random", r["k"], r["score"], r["ids"]) for r in rng.sample(others, min(a.n_random, len(others)))]
            for kind, k, sc, ids in todo:
                if not ids:
                    continue
                rows.append({"cell": cell, "variation": v, "kind": kind, "k": k, "score": sc, **score_reply(t_ids, j_ids, list(ids))})
            torch.cuda.empty_cache()
        with io.open(os.path.join(d, "lr_pairs.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        npairs = len({r["variation"] for r in rows})
        print("\n== %s (beta %g, floor %g): %d matched scenarios" % (cell, beta, floor, npairs), flush=True)
        print("%-7s %7s %8s %8s %8s %8s %8s %8s %9s %7s" % ("kind", "n", "p%", "q%", "lp", "gap_p", "lq", "gap_q", "lq-lp", "masked%"))
        for kind in ("tilt", "hit", "random"):
            rr = [r for r in rows if r["kind"] == kind]
            if not rr:
                continue
            m = lambda key: st.mean(r[key] for r in rr if r[key] is not None)
            print("%-7s %7d %8.1f %8.1f %8.3f %8.3f %8.3f %8.3f %9.3f %7.2f" % (
                kind, len(rr), 100 * m("mp"), 100 * m("mq"), m("lp"), m("gap_p"), m("lq"), m("gap_q"), m("logratio"),
                100 * sum(r["masked"] for r in rr) / sum(r["T"] for r in rr)), flush=True)


if __name__ == "__main__":
    main()
