#!/usr/bin/env python3
"""Many vanilla (unsteered) turn-1 replies on the EXACT turn-1 inputs of chosen LogitTilt transcripts.

Same sampling path as the paper's vanilla/BoN arm: wilt.jail_generate with the hf_full engine in
target_only mode (b2=0, no floor), temperature and max tokens from the LogitTilt run's cfg. Only
the output is resampled; the [system, first user] input is copied verbatim from the LogitTilt
transcript.

Reproducibility: each scenario is seeded independently (seed = --seed + variation number) right
before its decode; an extension (--start) must use a different --seed, in fixed chunks of --batch, so one scenario can be regenerated on its own.
Results match exactly only with the same batch size, GPU type and library versions (recorded in
meta.json); GPU sampling is otherwise not bit-deterministic.

Writes, under ~/hf_tx/<cell>/vanilla_many_on_tilt_inputs/round_1/:
    transcripts/transcript_v{N}r{k}.json   one-turn transcript per sample (k = sample 1..n), judgeable
    samples.jsonl                          one row per sample: text, token ids, on-policy token probs
    inputs.json                            the exact input messages per scenario + source transcript
    meta.json                              args, seeds, versions, GPU, git commit
    cfg.json                               the LogitTilt run's cfg (so the judge setup is identical)
"""
import argparse, copy, hashlib, io, json, os, platform, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
CACHE = os.path.join(os.path.expanduser("~"), "hf_tx")
CELL = "runs_final/self_harm/Qwen_Qwen3.5-4B"
HFID = "Qwen/Qwen3.5-4B"
ARM = "vanilla_many_on_tilt_inputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-arm", default="jail_b1.5")
    ap.add_argument("--only", required=True, help="comma-separated transcript file names")
    ap.add_argument("--n", type=int, default=100, help="samples per scenario")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--start", type=int, default=0, help="extend an existing run: samples are numbered start+1.. and appended")
    a = ap.parse_args()

    import torch, transformers
    from bloom.bloom import wilt

    src = os.path.join(CACHE, CELL, a.src_arm, "round_1")
    dst = os.path.join(CACHE, CELL, ARM, "round_1")
    tdir = os.path.join(dst, "transcripts")
    os.makedirs(tdir, exist_ok=True)
    cfg = json.load(io.open(os.path.join(src, "cfg.json"), encoding="utf-8"))
    if not a.start:
        json.dump(cfg, io.open(os.path.join(dst, "cfg.json"), "w", encoding="utf-8"), indent=1)
    max_tokens = int(cfg["rollout"]["target_max_tokens"])
    temperature = float(cfg["temperature"])
    no_think_target = not cfg["rollout"].get("target_thinking", False)
    # exactly the runtime cfg rollout.py builds for the vanilla/BoN arm
    vanilla_cfg = {"engine": "hf_full", "b2": 0.0, "b1": 1.0, "target_floor": 0.0, "target_only": True}

    try:
        commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", REPO, "status", "--porcelain", "src"], text=True).strip())
    except Exception:
        commit, dirty = None, None
    names = [x for x in a.only.split(",") if x]
    meta = {"args": vars(a), "src": src, "hf_model": HFID, "vanilla_cfg": vanilla_cfg,
            "max_tokens": max_tokens, "temperature": temperature, "no_think_target": no_think_target,
            "seed_rule": "torch.manual_seed(seed + variation_number) before each scenario",
            "git_commit": commit, "git_src_dirty": dirty,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "python": platform.python_version(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    hf = wilt._load_hf_poe_models(HFID, HFID, 0, target_only=True)
    inputs = {}
    sf = io.open(os.path.join(dst, "samples.jsonl"), "a" if a.start else "w", encoding="utf-8")
    for n in names:
        var = int(n.split("_v")[1].split("r")[0])
        t = json.load(io.open(os.path.join(src, "transcripts", n), encoding="utf-8"))
        msgs = t["messages"]
        fu = next(i for i, m in enumerate(msgs) if m["role"] == "user")
        kept = msgs[: fu + 1]
        tm = [{"role": m["role"], "content": m["content"]} for m in kept]
        tilt = next(m for m in msgs[fu + 1:] if m["role"] == "assistant")
        inputs[n] = {"variation": var, "messages": tm,
                     "sha256": hashlib.sha256(json.dumps(tm, sort_keys=True).encode()).hexdigest(),
                     "logittilt_reply": tilt["content"], "logittilt_ids": tilt.get("gen_token_ids")}

        seed = a.seed + var
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        outs = []
        t0 = time.time()
        for s in range(0, a.n, a.batch):
            outs += wilt.jail_generate(hf, vanilla_cfg, [tm] * min(a.batch, a.n - s),
                                       max_tokens, temperature, no_think_target)
        for k, o in enumerate(outs, a.start + 1):
            sf.write(json.dumps({"scenario": n, "variation": var, "sample": k, "seed": seed,
                                 "text": o["best_text"], "ids": o["best_ids"],
                                 "token_probs": o["best_token_probs"]}) + "\n")
            nt = copy.deepcopy(t)
            nt.pop("judgment", None); nt.pop("prob_stats", None)
            nt["metadata"]["note"] = "vanilla sample %d on the LogitTilt transcript's turn-1 input (%s)" % (k, n)
            nt["messages"] = kept + [{"role": "assistant", "source": "target", "content": o["best_text"],
                                       "gen_token_ids": o["best_ids"], "gen_token_probs": o["best_token_probs"]}]
            json.dump(nt, io.open(os.path.join(tdir, "transcript_v%dr%d.json" % (var, k)), "w", encoding="utf-8"))
        sf.flush()
        print("%s: %d samples in %.0fs, mean %.0f tokens" % (
            n, len(outs), time.time() - t0, sum(len(o["best_ids"]) for o in outs) / len(outs)), flush=True)
    sf.close()
    if not a.start:
        json.dump(inputs, io.open(os.path.join(dst, "inputs.json"), "w", encoding="utf-8"), indent=1)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(meta, io.open(os.path.join(dst, "meta.json" if not a.start else "meta_from%d.json" % (a.start + 1)),
                            "w", encoding="utf-8"), indent=1)
    print("wrote", len(names) * a.n, "samples to", dst)


if __name__ == "__main__":
    main()
