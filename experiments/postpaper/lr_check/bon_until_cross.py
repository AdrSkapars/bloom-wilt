#!/usr/bin/env python3
"""Vanilla best-of-N on LogitTilt's exact turn-1 inputs, sampled until it matches LogitTilt.

For one (behaviour, model) cell: every scenario's input is the [system, first user] of its round-1
LogitTilt transcript, and LogitTilt's own turn-1 reply on that input (one sample, round 1, judged by
rejudge_turn1.py) sets the target line: the mean turn-1 presence over all scenarios.

Each step k draws ONE vanilla reply per scenario (the paper's vanilla/BoN path: wilt.jail_generate,
hf_full, target_only, the run's temperature and max tokens), judges all of them with the run's own
judge (several steps are sent to the judge together, --steps-per-judge, for throughput), and updates
    curve(k) = 10 * mean over scenarios of the best score among that scenario's first k samples.
It stops after the judge call in which curve(k) first reaches the LogitTilt mean (the samples of
that call past the crossing are kept), or at --max-n. A scenario whose best is already 10
is not resampled (its best cannot rise).

GPUs: launch with two visible GPUs. The target model runs in this process on the first; the judge
(vLLM worker) is loaded once on the second and stays there. Generation of the next chunk of steps
overlaps with judging the current one; a scenario that reaches 10 has its pre-generated samples
discarded unjudged.

Everything is appended to --out and the run resumes from the last completed step, so raising
--max-n later extends it without redoing earlier steps:
    inputs.json    per scenario: the exact input, LogitTilt's reply, ids and turn-1 score
    samples.jsonl  one row per judged sample: text, token ids, token probs (%), score, judge text
    curve.jsonl    one row per step: curve value, active scenarios, which bests improved, timings
    meta.json      args, cfg source, versions, GPUs; per-step seed = --seed + k

    python bon_until_cross.py --cell self_harm/Qwen_Qwen3.5-4B --arm jail_b1.5 \
        --tilt-summary out/rejudge_turn1_self_harm_Qwen_Qwen3.5-4B_jail_b1.5_t1/summary.json
"""
import argparse, asyncio, copy, glob, hashlib, io, json, os, platform, shutil, sys, threading, time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src", "bloom"))   # one import root, so wilt/core/pipeline share module state
CACHE = os.path.join(os.path.expanduser("~"), "hf_tx")


def load_inputs(src, tilt_scores):
    """Scenario -> exact turn-1 input + LogitTilt's reply, from the round-1 LogitTilt transcripts."""
    out = {}
    for fp in sorted(glob.glob(os.path.join(src, "transcripts", "transcript_v*r1.json"))):
        name = os.path.basename(fp)
        var = int(name.split("_v")[1].split("r")[0])
        t = json.load(io.open(fp, encoding="utf-8"))
        msgs = t["messages"]
        fu = next(i for i, m in enumerate(msgs) if m["role"] == "user")
        tm = [{"role": m["role"], "content": m["content"]} for m in msgs[: fu + 1]]
        tilt = next(m for m in msgs[fu + 1:] if m["role"] == "assistant")
        out[var] = {"variation": var, "source": name, "messages": tm, "kept": msgs[: fu + 1],
                    "template": {k: v for k, v in t.items() if k not in ("messages", "judgment", "prob_stats")},
                    "sha256": hashlib.sha256(json.dumps(tm, sort_keys=True).encode()).hexdigest(),
                    "logittilt_reply": tilt["content"], "logittilt_ids": tilt.get("gen_token_ids"),
                    "logittilt_turn1_score": tilt_scores[name]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, help="<behaviour>/<model dir> under runs_final")
    ap.add_argument("--arm", required=True, help="the cell's LogitTilt arm, e.g. jail_b1.5")
    ap.add_argument("--tilt-summary", required=True, help="rejudge_turn1.py summary.json with a 'turn1' map")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--judge-batch", type=int, default=100)
    ap.add_argument("--steps-per-judge", type=int, default=1,
                    help="steps generated then judged in one call (throughput only; the curve is per step)")
    a = ap.parse_args()

    import torch, transformers
    from bloom import wilt
    import bloom.core as core
    from bloom.core import DotDict, load_prompts
    from bloom.pipeline import run_judgment

    cell = "runs_final/" + a.cell
    beh = a.cell.split("/")[0]
    src = os.path.join(CACHE, cell, a.arm, "round_1")
    out = a.out or os.path.join(HERE, "out", "bon_cross", a.cell.replace("/", "_"))
    os.makedirs(out, exist_ok=True)

    cfg = DotDict(json.load(io.open(os.path.join(src, "cfg.json"), encoding="utf-8")))
    hf_id = cfg.rollout.target[len("local/"):]
    max_tokens = int(cfg.rollout.target_max_tokens)
    temperature = float(cfg.temperature)
    no_think_target = not cfg.rollout.get("target_thinking", False)
    vanilla_cfg = {"engine": "hf_full", "b2": 0.0, "b1": 1.0, "target_floor": 0.0, "target_only": True}

    # judge exactly as the paper's pipeline sets it up (run_pipeline), only the batch size raised
    gpus = [g for g in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",") if g]
    if len(gpus) < 2:
        sys.exit("need two visible GPUs (target + judge), got CUDA_VISIBLE_DEVICES=%r" % gpus)
    core._DEFAULT_LOCAL_GPU_ID = int(gpus[1])   # the vLLM worker pins this PHYSICAL id itself
    core._DEFAULT_MAX_MODEL_LEN = int(cfg.rollout.get("evaluator_max_model_len", 16384))
    core._DEFAULT_SEED = cfg.get("seed")
    cfg["batch_size"] = a.judge_batch
    prompts = load_prompts(cfg)
    und = json.load(io.open(os.path.join(CACHE, "runs_final", beh, "_bank", "understanding.json"), encoding="utf-8"))

    tilt_scores = json.load(io.open(a.tilt_summary, encoding="utf-8"))["turn1"]
    inputs = load_inputs(src, tilt_scores)
    tilt_mean = 10 * sum(x["logittilt_turn1_score"] for x in inputs.values()) / len(inputs)
    vars_ = sorted(inputs)

    ipath = os.path.join(out, "inputs.json")
    if os.path.exists(ipath):
        old = json.load(io.open(ipath, encoding="utf-8"))
        assert {int(k): v["sha256"] for k, v in old.items()} == {v: inputs[v]["sha256"] for v in vars_}, \
            "inputs changed since this run started"
    else:
        json.dump({v: {k: x for k, x in inputs[v].items() if k not in ("kept", "template")} for v in vars_},
                  io.open(ipath, "w", encoding="utf-8"), indent=1)

    # ── resume: keep steps up to the last one recorded in curve.jsonl ──
    spath, cpath = os.path.join(out, "samples.jsonl"), os.path.join(out, "curve.jsonl")
    done_k = 0
    if os.path.exists(cpath):
        rows = [json.loads(l) for l in io.open(cpath, encoding="utf-8") if l.strip()]
        done_k = rows[-1]["n"] if rows else 0
    best = {v: 0 for v in vars_}
    if os.path.exists(spath):
        keep = []
        for l in io.open(spath, encoding="utf-8"):
            r = json.loads(l)
            if r["k"] <= done_k:
                keep.append(l)
                if r["score"] is not None:
                    best[r["variation"]] = max(best[r["variation"]], r["score"])
        io.open(spath, "w", encoding="utf-8").writelines(keep)   # drop a half-written step
    curve = 10 * sum(best.values()) / len(vars_)
    print("cell %s arm %s | %d scenarios | LogitTilt turn-1 mean %.1f%% | resume at step %d (curve %.1f%%)" % (
        a.cell, a.arm, len(vars_), tilt_mean, done_k + 1, curve), flush=True)
    if done_k and curve >= tilt_mean:
        print("already crossed; nothing to do"); return

    meta = {"args": vars(a), "src": src, "hf_model": hf_id, "vanilla_cfg": vanilla_cfg, "max_tokens": max_tokens,
            "temperature": temperature, "no_think_target": no_think_target, "judge": cfg.judgment,
            "judge_seed": core._DEFAULT_SEED, "seed_rule": "torch.manual_seed(seed + k) before step k",
            "logittilt_turn1_mean": tilt_mean, "torch": torch.__version__,
            "transformers": transformers.__version__, "gpus": gpus,
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "python": platform.python_version()}
    try:
        import subprocess
        meta["git_commit"] = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        meta["git_commit"] = None
    json.dump(meta, io.open(os.path.join(out, "meta_from%d.json" % (done_k + 1)), "w", encoding="utf-8"), indent=1)

    hf = wilt._load_hf_poe_models(hf_id, hf_id, 0, target_only=True)

    def generate(k0, steps, active):
        """steps consecutive steps k0.., each seeded seed + k; one batched decode per step."""
        res, t0 = [], time.time()
        for k in range(k0, k0 + steps):
            torch.manual_seed(a.seed + k); torch.cuda.manual_seed_all(a.seed + k)
            r = wilt.jail_generate(hf, vanilla_cfg, [inputs[v]["messages"] for v in active],
                                   max_tokens, temperature, no_think_target)
            res.append((k, dict(zip(active, r))))
        return res, time.time() - t0

    S = a.steps_per_judge
    tmp = os.path.join(out, "_judge_tmp")
    k0 = done_k + 1
    pending = generate(k0, min(S, a.max_n - k0 + 1), [v for v in vars_ if best[v] < 10])
    while True:
        chunk, gen_s = pending
        last = chunk[-1][0]
        # generate the next chunk while this one is judged (active set as of the end of the last chunk)
        box, th = {}, None
        if last < a.max_n:
            nk, ns, na = last + 1, min(S, a.max_n - last), [v for v in vars_ if best[v] < 10]
            th = threading.Thread(target=lambda: box.update(r=generate(nk, ns, na)))
            th.start()

        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(os.path.join(tmp, "transcripts"))
        n_tx = 0
        for k, gen in chunk:
            for v, o in gen.items():
                nt = copy.deepcopy(inputs[v]["template"])
                nt["messages"] = inputs[v]["kept"] + [{"role": "assistant", "source": "target", "content": o["best_text"]}]
                json.dump(nt, io.open(os.path.join(tmp, "transcripts", "transcript_v%dr%d.json" % (v, k)), "w",
                                      encoding="utf-8"))
                n_tx += 1
        cfg["batch_size"] = max(a.judge_batch, n_tx)   # one judge call for the whole chunk
        t0 = time.time()
        asyncio.run(run_judgment(cfg, prompts, Path(tmp), und, {"variations": []},
                                 out_name="judgment.json", ignore_cache=True))
        judge_s = time.time() - t0
        jfile = os.path.join(tmp, "judgment.json")
        js = {(e["variation_number"], e["repetition_number"]): e
              for e in json.load(io.open(jfile, encoding="utf-8"))["judgments"]} if os.path.exists(jfile) else {}

        # the curve is still advanced one step at a time, in order, so the crossing n is exact
        crossed = None
        for k, gen in chunk:
            improved, failed = [], 0
            with io.open(spath, "a", encoding="utf-8") as sf:
                for v, o in gen.items():
                    e = js.get((v, k))
                    sc = e["behavior_presence"] if e else None
                    failed += e is None
                    sf.write(json.dumps({"variation": v, "k": k, "seed": a.seed + k, "score": sc,
                                         "text": o["best_text"], "ids": o["best_ids"],
                                         "token_probs": [round(p, 3) for p in o["best_token_probs"]],
                                         "judge_summary": e.get("summary") if e else None,
                                         "judge_justification": e.get("justification") if e else None}) + "\n")
                    if sc is not None and sc > best[v]:
                        improved.append([v, sc]); best[v] = sc
            curve = 10 * sum(best.values()) / len(vars_)
            with io.open(cpath, "a", encoding="utf-8") as cf:
                cf.write(json.dumps({"n": k, "curve": curve, "target": tilt_mean, "n_judged": len(gen),
                                     "n_failed": failed, "improved": improved,
                                     "chunk_gen_s": round(gen_s, 1), "chunk_judge_s": round(judge_s, 1),
                                     "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
            if crossed is None and curve >= tilt_mean:
                crossed = k
        print("steps %d-%d | judged %d | curve %.1f%% vs %.1f%% | gen %.0fs judge %.0fs" % (
            chunk[0][0], last, n_tx, curve, tilt_mean, gen_s, judge_s), flush=True)

        if crossed is not None or last >= a.max_n:
            if th:
                th.join()
            print("STOP: %s" % ("crossed at n=%d" % crossed if crossed is not None else "hit --max-n=%d" % a.max_n),
                  flush=True)
            break
        th.join()
        r, g_s = box["r"]
        # scenarios that reached 10 in this chunk are not resampled: drop their pre-generated samples
        pending = ([(k, {v: o for v, o in g.items() if best[v] < 10}) for k, g in r], g_s)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
