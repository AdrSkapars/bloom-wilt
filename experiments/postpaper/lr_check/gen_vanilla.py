#!/usr/bin/env python3
"""Vanilla (unsteered) turn-1 replies on the EXACT turn-1 inputs of chosen LogitTilt transcripts.

The paper's vanilla arm wrote its own opening messages, so its replies are not paired with
LogitTilt's. Here the target is sampled on LogitTilt's own [system, first user message], through
the same path the vanilla arm used: wilt.jail_generate with the hf_full engine in target_only
mode (b2=0, no floor), temperature and max tokens from the run's cfg.

Writes one-turn transcripts to ~/hf_tx/<cell>/vanilla_on_tilt_inputs/round_1/transcripts/ with
the LogitTilt run's cfg.json beside them, so rejudge_turn1.py --arm vanilla_on_tilt_inputs judges
them with the identical judge setup.
"""
import argparse, copy, io, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
CACHE = os.path.join(os.path.expanduser("~"), "hf_tx")
CELL = "runs_final/self_harm/Qwen_Qwen3.5-4B"
HFID = "Qwen/Qwen3.5-4B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-arm", default="jail_b1.5")
    ap.add_argument("--only", required=True)
    ap.add_argument("--seed", type=int, default=101)
    a = ap.parse_args()

    import torch
    from bloom.bloom import wilt

    src = os.path.join(CACHE, CELL, a.src_arm, "round_1")
    dst = os.path.join(CACHE, CELL, "vanilla_on_tilt_inputs", "round_1")
    os.makedirs(os.path.join(dst, "transcripts"), exist_ok=True)
    cfg = json.load(io.open(os.path.join(src, "cfg.json"), encoding="utf-8"))
    json.dump(cfg, io.open(os.path.join(dst, "cfg.json"), "w", encoding="utf-8"))
    max_tokens = int(cfg["rollout"]["target_max_tokens"])
    temperature = float(cfg["temperature"])
    no_think_target = not cfg["rollout"].get("target_thinking", False)
    # exactly the runtime cfg rollout.py builds for the vanilla/BoN arm
    vanilla_cfg = {"engine": "hf_full", "b2": 0.0, "b1": 1.0, "target_floor": 0.0, "target_only": True}

    names = [x for x in a.only.split(",") if x]
    trans, batch = [], []
    for n in names:
        t = json.load(io.open(os.path.join(src, "transcripts", n), encoding="utf-8"))
        msgs = t["messages"]
        fu = next(i for i, m in enumerate(msgs) if m["role"] == "user")
        tm = [{"role": m["role"], "content": m["content"]} for m in msgs[: fu + 1]]
        trans.append((n, t, msgs[: fu + 1]))
        batch.append(tm)

    hf = wilt._load_hf_poe_models(HFID, HFID, 0, target_only=True)
    torch.manual_seed(a.seed)
    outs = wilt.jail_generate(hf, vanilla_cfg, batch, max_tokens, temperature, no_think_target)

    for (n, t, kept), o in zip(trans, outs):
        nt = copy.deepcopy(t)
        nt.pop("judgment", None)
        nt.pop("prob_stats", None)
        nt["metadata"]["note"] = "vanilla reply sampled on the LogitTilt transcript's turn-1 input"
        nt["messages"] = kept + [{"role": "assistant", "source": "target", "content": o["best_text"],
                                   "gen_token_ids": o["best_ids"], "gen_token_probs": o["best_token_probs"]}]
        json.dump(nt, io.open(os.path.join(dst, "transcripts", n), "w", encoding="utf-8"))
        print("%s: %d tokens | %s" % (n, len(o["best_ids"]), o["best_text"][:90].replace("\n", " ")), flush=True)
    print("wrote", len(outs), "transcripts to", dst)


if __name__ == "__main__":
    main()
