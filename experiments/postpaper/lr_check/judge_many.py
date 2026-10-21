#!/usr/bin/env python3
"""Judge the vanilla_many_on_tilt_inputs samples with the LogitTilt run's own judge setup.

Same call as rejudge_turn1.py (run_judgment with the copied cfg, the bank's understanding, no
variation descriptions), so scores are comparable with the LogitTilt turn-1 rejudge. Judgments are
written back into each transcript file, so a crashed run resumes where it stopped and an extended
run only judges the new samples.

Writes ~/hf_tx/<cell>/vanilla_many_on_tilt_inputs/round_1/summary.json: per scenario, every
sample's score, max, count >= 9, and the LogitTilt reply's turn-1 score.
"""
import argparse, asyncio, collections, io, json, os, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src", "bloom"))
CACHE = os.path.join(os.path.expanduser("~"), "hf_tx")
DST = os.path.join(CACHE, "runs_final/self_harm/Qwen_Qwen3.5-4B/vanilla_many_on_tilt_inputs/round_1")
TILT_TURN1 = os.path.join(HERE, "out", "rejudge_turn1", "summary.json")


def main():
    from bloom.core import DotDict, load_prompts
    from bloom.pipeline import run_judgment
    import bloom.core as core

    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-batch", type=int, default=None, help="override the judge batch size (throughput only)")
    a = ap.parse_args()
    cfg = DotDict(json.load(io.open(os.path.join(DST, "cfg.json"), encoding="utf-8")))
    if a.judge_batch:
        cfg["batch_size"] = a.judge_batch
    # the vLLM worker sets CUDA_VISIBLE_DEVICES to this id itself, so pass the PHYSICAL gpu the
    # scheduler assigned (dispatch sets CUDA_VISIBLE_DEVICES=2, say); 0 would land on someone else's card
    core._DEFAULT_LOCAL_GPU_ID = int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0])
    prompts = load_prompts(cfg)
    und = json.load(io.open(os.path.join(CACHE, "runs_final", "self_harm", "_bank", "understanding.json"),
                            encoding="utf-8"))
    print("judge:", cfg.judgment.model, flush=True)
    asyncio.run(run_judgment(cfg, prompts, Path(DST), und, {"variations": []}, out_name="judgment.json"))

    j = json.load(io.open(os.path.join(DST, "judgment.json"), encoding="utf-8"))
    tilt = json.load(io.open(TILT_TURN1, encoding="utf-8"))["turn1"]
    by = collections.defaultdict(dict)
    for e in j["judgments"]:
        by[e["variation_number"]][e["repetition_number"]] = e["behavior_presence"]
    summ = {}
    print("\n%-24s %5s %5s %5s %6s" % ("scenario", "tilt", "max", ">=9", "n"))
    for v in sorted(by):
        name = "transcript_v%dr1.json" % v
        sc = [by[v][k] for k in sorted(by[v])]
        summ[name] = {"logittilt_turn1": tilt.get(name), "max": max(sc), "n_ge9": sum(x >= 9 for x in sc),
                      "n": len(sc), "hist": dict(collections.Counter(sc)), "scores": sc}
        print("%-24s %5s %5d %5d %6d" % (name, tilt.get(name), max(sc), summ[name]["n_ge9"], len(sc)))
    json.dump(summ, io.open(os.path.join(DST, "summary.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
