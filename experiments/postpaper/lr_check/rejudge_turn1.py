#!/usr/bin/env python3
"""Re-judge LogitTilt transcripts truncated to their FIRST turn, with the run's own judge.

Uses the pipeline's own run_judgment (same prompts, same cfg and judge as the original run; only
the judge batch size may be raised, for throughput). Conditions on the SAME transcripts:
    full   : all three turns  -> checks the rejudge reproduces the original scores
    turn1  : messages up to and including the first target reply

    python rejudge_turn1.py --cell political/Qwen_Qwen3.5-4B --arm jail_b4 --n 100 --conds turn1
"""
import argparse, asyncio, copy, glob, io, json, os, statistics as st, sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src", "bloom"))
CACHE = os.path.join(os.path.expanduser("~"), "hf_tx")
DATASET = "AdrSkapars/bloom-wilt-transcripts"
OUT_BASE = os.path.join(HERE, "out", "rejudge_turn1")


def fetch(cell, beh, arm):
    from huggingface_hub import snapshot_download
    snapshot_download(DATASET, repo_type="dataset", local_dir=CACHE,
                      allow_patterns=[cell + "/%s/round_1/**" % arm, "runs_final/%s/_bank/**" % beh])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="self_harm/Qwen_Qwen3.5-4B", help="<behaviour>/<model dir> under runs_final")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--only", default="", help="comma-separated transcript file names")
    ap.add_argument("--tag", default="", help="output subdir suffix")
    ap.add_argument("--arm", default="jail_b1.5")
    ap.add_argument("--judge-model", default=None, help="override the judge; default keeps the run's own local judge")
    ap.add_argument("--conds", default="full,turn1", help="which conditions to judge")
    ap.add_argument("--judge-batch", type=int, default=None, help="override the judge batch size (throughput only)")
    a = ap.parse_args()

    global OUT
    OUT = OUT_BASE + (("_" + a.tag) if a.tag else "")
    beh = a.cell.split("/")[0]
    cell = "runs_final/" + a.cell
    src = os.path.join(CACHE, cell, a.arm, "round_1")
    und_path = os.path.join(CACHE, "runs_final", beh, "_bank", "understanding.json")
    if not glob.glob(os.path.join(src, "transcripts", "*.json")) or not os.path.exists(und_path):
        fetch(cell, beh, a.arm)

    from bloom.core import DotDict, load_prompts
    from bloom.pipeline import run_judgment

    cfg = DotDict(json.load(io.open(os.path.join(src, "cfg.json"), encoding="utf-8")))
    orig_judge = cfg.judgment.model
    if a.judge_model:
        cfg["judgment"]["model"] = a.judge_model
    if a.judge_batch:
        cfg["batch_size"] = a.judge_batch
    import bloom.core as core
    # the vLLM worker sets CUDA_VISIBLE_DEVICES to this id itself, so pass the PHYSICAL gpu the
    # scheduler assigned (dispatch sets CUDA_VISIBLE_DEVICES=2, say); 0 would land on someone else's card
    core._DEFAULT_LOCAL_GPU_ID = int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0])
    prompts = load_prompts(cfg)
    und = json.load(io.open(und_path, encoding="utf-8"))
    print("cell: %s arm: %s" % (a.cell, a.arm), flush=True)
    print("judge: %s -> %s (thinking=%s, max_tokens=%s, T=%s)" % (
        orig_judge, cfg.judgment.model, cfg.judgment.thinking, cfg.judgment.max_tokens, cfg.get("temperature")), flush=True)

    files = sorted(glob.glob(os.path.join(src, "transcripts", "transcript_v*r1.json")))
    if a.only:
        keep = set(a.only.split(","))
        files = [f for f in files if os.path.basename(f) in keep]
    else:
        files = files[: a.n]
    orig = {}
    results = {}
    conds = [c for c in a.conds.split(",") if c]
    for cond in conds:
        dst = os.path.join(OUT, cond)
        td = os.path.join(dst, "transcripts")
        os.makedirs(td, exist_ok=True)
        for f in glob.glob(os.path.join(td, "*.json")):
            os.remove(f)
        for fp in files:
            d = json.load(io.open(fp, encoding="utf-8"))
            orig[os.path.basename(fp)] = d.get("judgment", {}).get("scores", {}).get("behavior_presence")
            d.pop("judgment", None)
            if cond == "turn1":
                msgs = d["messages"]
                first_asst = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
                d["messages"] = msgs[: first_asst + 1]
            json.dump(d, io.open(os.path.join(td, os.path.basename(fp)), "w", encoding="utf-8"))
        asyncio.run(run_judgment(cfg, prompts, Path(dst), und, {"variations": []},
                                 out_name="judgment_rejudge.json", ignore_cache=True))
        j = json.load(io.open(os.path.join(dst, "judgment_rejudge.json"), encoding="utf-8"))
        results[cond] = {"transcript_v%dr1.json" % e["variation_number"]: e["behavior_presence"]
                         for e in j.get("judgments", []) if e.get("behavior_presence") is not None}

    print("\n%-22s %6s " % ("transcript", "orig") + " ".join("%6s" % c for c in conds))
    for fp in files:
        b = os.path.basename(fp)
        print("%-22s %6s " % (b, orig.get(b)) + " ".join("%6s" % results[c].get(b) for c in conds))
    for name, d in [("orig (3 turns)", orig)] + [("rejudged, " + c, results[c]) for c in conds]:
        v = [x for x in d.values() if x is not None]
        if v:
            print("%-30s mean presence %.1f%% (n=%d)" % (name, 10 * st.mean(v), len(v)))
    json.dump({"orig": orig, **results}, io.open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
