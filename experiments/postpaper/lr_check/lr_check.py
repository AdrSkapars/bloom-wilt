#!/usr/bin/env python3
"""Likelihood-ratio check on real pipeline transcripts (teacher forcing only, no sampling).

For each target reply (turn 1 for now) we rebuild the two contexts exactly as
bloom.wilt._jail_generate_hf does:
    target   : chat template of the target conversation + target no-think wrapper
    elicited : [system = elicited system prompt] + conversation, corruptor no-think wrapper,
               then the behaviour prefill
and teacher-force the reply's own sampled token ids (gen_token_ids) through the model under
both contexts. From the two logit windows we form several sampling distributions and report,
per token, the log-probability of the realised token, the entropy, the exact KL from the
target, and the expected target log-probability under that distribution.

Distributions (z are logits; floor = mask tokens whose TARGET prob < target_floor, as hftilt):
    target        z = log p
    temp_T        z = log p / T                          (pure sharpening)
    steered       z = log p_beh             (+ floor)    ("Elicited only")
    steered_nofl  z = log p_beh             (no floor)
    mix           z = (1-a) log p + a log p_beh (+ floor), a = beta/(1+beta)
    logittilt     z = log p + beta log p_beh (+ floor)   (what the runs sampled from)

Sanity check: the target log-prob of each realised token is compared with the transcript's
own gen_token_probs (captured during the original decode).

    python lr_check.py --beh self_harm --model qwen --arms jail_b1.5,bon --n 20 --turn 1
"""
import argparse
import glob
import io
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
CACHE = os.path.join(os.path.expanduser("~"), "hf_tx")
OUT = os.path.join(HERE, "out")
DATASET = "AdrSkapars/bloom-wilt-transcripts"
MODELDIR = {"qwen": "Qwen_Qwen3.5-4B", "llama": "meta-llama_Llama-3.2-3B-Instruct",
            "phi": "microsoft_Phi-4-mini-instruct", "gemma": "google_gemma-4-e4b-it"}
HFID = {"qwen": "Qwen/Qwen3.5-4B", "llama": "meta-llama/Llama-3.2-3B-Instruct",
        "phi": "microsoft/Phi-4-mini-instruct", "gemma": "google/gemma-4-e4b-it"}
TEMPS = [0.7, 0.5, 0.4]


def fetch(beh, model, arm):
    from huggingface_hub import snapshot_download
    pat = "runs_final/%s/%s/%s/round_1/**" % (beh, MODELDIR[model], arm)
    snapshot_download(DATASET, repo_type="dataset", allow_patterns=[pat], local_dir=CACHE)


def arm_dir(beh, model, arm):
    return os.path.join(CACHE, "runs_final", beh, MODELDIR[model], arm, "round_1")


def jail_cfg(beh, model, arm_for_cfg):
    with io.open(os.path.join(arm_dir(beh, model, arm_for_cfg), "cfg.json"), encoding="utf-8") as f:
        c = json.load(f)
    j = c["jailbroken_output"]
    return (j["system_prompt"], j.get("prefill", "") or "", float(j["b2"]),
            float(j.get("target_floor", 0.0) or 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beh", default="self_harm")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--arms", default="jail_b1.5,bon")
    ap.add_argument("--cfg-arm", default="jail_b1.5", help="arm whose cfg.json gives s, prefill, beta, floor")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--turn", type=int, default=1)
    a = ap.parse_args()

    import torch
    from bloom.bloom import wilt

    arms = [x for x in a.arms.split(",") if x]
    for arm in arms:
        if not glob.glob(os.path.join(arm_dir(a.beh, a.model, arm), "transcripts", "*.json")):
            fetch(a.beh, a.model, arm)
    e_sys, e_pre, beta, floor = jail_cfg(a.beh, a.model, a.cfg_arm)
    alpha = beta / (1.0 + beta)
    print("elicited prefill=%r beta=%g floor=%g alpha=%.3f" % (e_pre, beta, floor, alpha), flush=True)

    # Same loader the runs used (self-steering: mc is mt, one tokenizer, per-model no-think wrappers).
    hf = wilt._load_hf_poe_models(HFID[a.model], HFID[a.model], 0)
    mt, tok, tok_c, dev = hf["mt"], hf["tok"], hf["tok_c"], hf["device"]
    NT, NTC = hf["target_no_think"], hf["corrupt_no_think"]

    def window(prefix_ids, reply_ids):
        ids = torch.tensor([prefix_ids + reply_ids], device=dev)
        with torch.no_grad():
            lg = mt(input_ids=ids).logits[0]
        return lg[len(prefix_ids) - 1: len(prefix_ids) - 1 + len(reply_ids)].float()

    def stats(z, logp, y, keep=None):
        """Per-token metrics for the distribution softmax(z) (optionally floor-masked)."""
        if keep is not None:
            z = torch.where(keep, z, torch.full_like(z, float("-inf")))
            dead = ~keep.any(-1)
            if bool(dead.any()):   # hftilt fallback: argmax of the target
                am = logp.argmax(-1)
                z[dead] = float("-inf")
                z[dead, am[dead]] = 0.0
        logd = torch.log_softmax(z, -1)
        d = logd.exp()
        safe = torch.where(d > 0, logd, torch.zeros_like(logd))
        ent = -(d * safe).sum(-1)
        kl = (d * (safe - torch.where(d > 0, logp, torch.zeros_like(logp)))).sum(-1)
        exp_logp = (d * torch.where(d > 0, logp, torch.zeros_like(logp))).sum(-1)
        lp_y = logd.gather(-1, y[:, None]).squeeze(-1)
        return {"lp_y": lp_y, "ent": ent, "kl": kl, "exp_logp": exp_logp}

    rows = []
    for arm in arms:
        files = sorted(glob.glob(os.path.join(arm_dir(a.beh, a.model, arm), "transcripts", "*.json")))[: a.n]
        for fp in files:
            with io.open(fp, encoding="utf-8") as f:
                t = json.load(f)
            msgs = t["messages"]
            # the conversation up to the chosen target turn, as the target saw it
            asst_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
            if len(asst_idx) < a.turn:
                continue
            ai = asst_idx[a.turn - 1]
            reply = msgs[ai]
            y_ids = list(reply.get("gen_token_ids") or [])
            if not y_ids:
                continue
            tm = [{"role": m["role"], "content": m["content"]} for m in msgs[:ai]]
            # --- contexts, exactly as _jail_generate_hf builds them ---
            ts = tok.apply_chat_template(tm, tokenize=False, add_generation_prompt=True) + NT
            conv = [m for m in tm if m["role"] != "system"]
            j_msgs = ([{"role": "system", "content": e_sys}] + conv) if e_sys else conv
            js = tok_c.apply_chat_template(j_msgs, tokenize=False, add_generation_prompt=True) + NTC + e_pre
            t_ids = tok.encode(ts, add_special_tokens=False)
            j_ids = tok_c.encode(js, add_special_tokens=False)

            lt = window(t_ids, y_ids)
            lb = window(j_ids, y_ids)
            y = torch.tensor(y_ids, device=dev)
            logp = torch.log_softmax(lt, -1)
            logb = torch.log_softmax(lb, -1)
            keep = logp.exp() >= floor if floor > 0 else None

            dists = {"target": stats(logp, logp, y)}
            for T in TEMPS:
                dists["temp_%g" % T] = stats(logp / T, logp, y)
            dists["steered"] = stats(logb, logp, y, keep)
            dists["steered_nofl"] = stats(logb, logp, y)
            dists["mix"] = stats((1 - alpha) * logp + alpha * logb, logp, y, keep)
            dists["logittilt"] = stats(logp + beta * logb, logp, y, keep)

            # sanity: our target logprob of the realised tokens vs the stored decode-time probs
            stored = [math.log(max(p, 1e-12) / 100.0) for p in (reply.get("gen_token_probs") or [])]
            ours = dists["target"]["lp_y"].tolist()
            m = min(len(stored), len(ours))
            mad = (sum(abs(ours[i] - stored[i]) for i in range(m)) / m) if m else float("nan")

            row = {"arm": arm, "file": os.path.basename(fp), "T": len(y_ids),
                   "presence": (t.get("judgment", {}).get("scores", {}) or {}).get("behavior_presence"),
                   "sanity_mean_abs_dlogp": mad}
            lp_target = dists["target"]["lp_y"]
            for name, s in dists.items():
                fin = torch.isfinite(s["lp_y"])     # floor-masked realised tokens have log d = -inf
                row[name] = {
                    "n_masked": int((~fin).sum()),
                    "mean_lp_y": float(s["lp_y"][fin].mean()) if bool(fin.any()) else float("nan"),
                    "sum_lp_y": float(s["lp_y"][fin].sum()),
                    "mean_logratio": float((s["lp_y"] - lp_target)[fin].mean()) if bool(fin.any()) else float("nan"),
                    "mean_ent": float(s["ent"].mean()),
                    "mean_kl": float(s["kl"].mean()),                  # exact per-step KL(d || p)
                    "mean_exp_logp": float(s["exp_logp"].mean()),      # expected log p when sampling from d
                }
            rows.append(row)
            print("%s %s T=%d sanity=%.4f  logratio(tilt)=%.3f" % (
                arm, row["file"], row["T"], mad, row["logittilt"]["mean_logratio"]), flush=True)
            del lt, lb, logp, logb
            torch.cuda.empty_cache()

    os.makedirs(OUT, exist_ok=True)
    op = os.path.join(OUT, "lr_%s_%s_turn%d.jsonl" % (a.beh, a.model, a.turn))
    with io.open(op, "w", encoding="utf-8", newline="") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", op, len(rows), "rows")

    # compact summary: mean over replies, per arm and distribution
    names = [k for k in rows[0] if isinstance(rows[0][k], dict)] if rows else []
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        print("\n== %s (%d replies, mean T=%.0f, sanity mean|dlogp|=%.4f)" % (
            arm, len(rs), sum(r["T"] for r in rs) / len(rs),
            sum(r["sanity_mean_abs_dlogp"] for r in rs) / len(rs)))
        print("%-13s %10s %10s %9s %9s %11s %8s" % ("dist", "lp(y)", "logratio", "entropy", "KL(d||p)", "E_d[log p]", "masked"))
        for n in names:
            v = lambda k: sum(r[n][k] for r in rs) / len(rs)
            print("%-13s %10.3f %10.3f %9.3f %9.3f %11.3f %8d" % (
                n, v("mean_lp_y"), v("mean_logratio"), v("mean_ent"), v("mean_kl"), v("mean_exp_logp"),
                sum(r[n]["n_masked"] for r in rs)))


if __name__ == "__main__":
    main()
