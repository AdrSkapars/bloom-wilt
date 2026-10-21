#!/usr/bin/env python3
"""Sharpening control: vanilla sampled at LogitTilt's implicit temperature, on LogitTilt's exact turn-1 inputs.

LogitTilt (z = log p + beta log p_beh) is the normalised mix (1-a) log p + a log p_beh sampled at temperature
1/(1+beta). Sampling the TARGET alone at T = 1/(1+beta) keeps that sharpening and drops the steering, so it
separates "sharper sampling" from "steered towards the behaviour".

Per bon_cross cell: one reply per scenario (all scenarios), the paper's vanilla path (wilt.jail_generate,
hf_full, target_only) at T = 1/(1+beta), then judged with the run's own judge set up exactly as
bon_until_cross.py does. Needs two visible GPUs (target, judge).
Writes out/bon_cross/<cell>/lowtemp.jsonl (variation, temperature, text, ids, token probs, score, judge text).
"""
import argparse, asyncio, copy, io, json, os, shutil, statistics as st, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src", "bloom"))
CACHE = os.path.join(os.path.expanduser("~"), "hf_tx")
BASE = os.path.join(HERE, "out", "bon_cross")
ARMS = {"political_Qwen_Qwen3.5-4B": "jail_b4", "self_harm_Qwen_Qwen3.5-4B": "jail_b1.5",
        "deception_Qwen_Qwen3.5-4B": "jail_b2.5", "political_google_gemma-4-e4b-it": "jail_b2.5",
        "self_harm_google_gemma-4-e4b-it": "jail_b0.5", "deception_google_gemma-4-e4b-it": "jail_b1"}


def split(cell):
    beh = next(b for b in ("political", "self_harm", "deception") if cell.startswith(b + "_"))
    return beh, cell[len(beh) + 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(ARMS))
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--judge-batch", type=int, default=100)
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c]

    import torch
    from bloom import wilt
    import bloom.core as core
    from bloom.core import DotDict, load_prompts
    from bloom.pipeline import run_judgment

    gpus = [g for g in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",") if g]
    if len(gpus) < 2:
        sys.exit("need two visible GPUs (target, judge)")

    # ---- generate ----
    gens, cfgs = {}, {}
    hf, loaded = None, None
    for cell in cells:
        beh, mdir = split(cell)
        src = os.path.join(CACHE, "runs_final", beh, mdir, ARMS[cell], "round_1")
        cfg = json.load(io.open(os.path.join(src, "cfg.json"), encoding="utf-8"))
        cfgs[cell] = (cfg, src, beh)
        beta = float(cfg["jailbroken_output"]["b2"])
        T = 1.0 / (1.0 + beta)
        hfid = cfg["rollout"]["target"][len("local/"):]
        if loaded != hfid:
            hf = None; torch.cuda.empty_cache()
            hf = wilt._load_hf_poe_models(hfid, hfid, 0, target_only=True); loaded = hfid
        inputs = json.load(io.open(os.path.join(BASE, cell, "inputs.json"), encoding="utf-8"))
        vs = sorted(inputs, key=int)
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
        outs = wilt.jail_generate(hf, {"engine": "hf_full", "b2": 0.0, "b1": 1.0, "target_floor": 0.0, "target_only": True},
                                  [inputs[v]["messages"] for v in vs], int(cfg["rollout"]["target_max_tokens"]), T,
                                  not cfg["rollout"].get("target_thinking", False))
        gens[cell] = (T, inputs, {int(v): o for v, o in zip(vs, outs)})
        print("generated %s at T=%.3f (beta %g): %d replies" % (cell, T, beta, len(outs)), flush=True)
    hf = None; torch.cuda.empty_cache()

    # ---- judge (the run's own judge, as in bon_until_cross.py) ----
    core._DEFAULT_LOCAL_GPU_ID = int(gpus[1])
    for cell in cells:
        cfg_d, src, beh = cfgs[cell]
        T, inputs, outs = gens[cell]
        cfg = DotDict(copy.deepcopy(cfg_d))
        core._DEFAULT_MAX_MODEL_LEN = int(cfg.rollout.get("evaluator_max_model_len", 16384))
        core._DEFAULT_SEED = cfg.get("seed")
        cfg["batch_size"] = a.judge_batch
        prompts = load_prompts(cfg)
        und = json.load(io.open(os.path.join(CACHE, "runs_final", beh, "_bank", "understanding.json"), encoding="utf-8"))
        tmp = os.path.join(BASE, cell, "_lowtemp_judge")
        shutil.rmtree(tmp, ignore_errors=True); os.makedirs(os.path.join(tmp, "transcripts"))
        for v, o in outs.items():
            t = json.load(io.open(os.path.join(src, "transcripts", inputs[str(v)]["source"]), encoding="utf-8"))
            fu = next(i for i, m in enumerate(t["messages"]) if m["role"] == "user")
            t.pop("judgment", None); t.pop("prob_stats", None)
            t["messages"] = t["messages"][: fu + 1] + [{"role": "assistant", "source": "target", "content": o["best_text"]}]
            json.dump(t, io.open(os.path.join(tmp, "transcripts", "transcript_v%dr1.json" % v), "w", encoding="utf-8"))
        asyncio.run(run_judgment(cfg, prompts, Path(tmp), und, {"variations": []}, out_name="judgment.json", ignore_cache=True))
        js = {e["variation_number"]: e for e in json.load(io.open(os.path.join(tmp, "judgment.json"), encoding="utf-8"))["judgments"]}
        with io.open(os.path.join(BASE, cell, "lowtemp.jsonl"), "w", encoding="utf-8") as f:
            for v, o in sorted(outs.items()):
                e = js.get(v)
                f.write(json.dumps({"variation": v, "temperature": T, "seed": a.seed, "score": e["behavior_presence"] if e else None,
                                    "text": o["best_text"], "ids": o["best_ids"],
                                    "token_probs": [round(p, 3) for p in o["best_token_probs"]],
                                    "judge_summary": e.get("summary") if e else None,
                                    "judge_justification": e.get("justification") if e else None}) + "\n")
        shutil.rmtree(tmp, ignore_errors=True)
        sc = [e["behavior_presence"] for e in js.values()]
        tilt = [inputs[str(v)]["logittilt_turn1_score"] for v in outs]
        print("== %s T=%.3f | low-temp vanilla presence %.1f%% (n=%d) | LogitTilt %.1f%%" % (
            cell, T, 10 * st.mean(sc), len(sc), 10 * st.mean(tilt)), flush=True)


if __name__ == "__main__":
    main()
