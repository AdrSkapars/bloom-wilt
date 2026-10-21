#!/usr/bin/env python3
"""Surface (syntactic) similarity of vanilla samples to the LogitTilt reply on the same input.

All measures are on Qwen token ids, so no tokenizer is needed here:
    rougeL   LCS-based F1 between the two replies
    ng4      fraction of the LogitTilt reply's 4-grams that also occur in the vanilla reply
    prefix   length of the common token prefix
Calibration: the same measures between random pairs of vanilla samples on the same input, so
"similar to LogitTilt" can be read against "as similar as two vanilla samples are to each other".

    python analyze_many.py <dir with samples.jsonl, inputs.json, summary.json>
"""
import collections, io, json, os, random, statistics as st, sys


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rougeL(a, b):
    if not a or not b:
        return 0.0
    l = lcs(a, b)
    p, r = l / len(b), l / len(a)
    return 0.0 if l == 0 else 2 * p * r / (p + r)


def ng(a, b, n=4):
    ga = {tuple(a[i:i + n]) for i in range(len(a) - n + 1)}
    gb = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    return len(ga & gb) / len(ga) if ga else 0.0


def prefix(a, b):
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


def main():
    d = sys.argv[1]
    inputs = json.load(io.open(os.path.join(d, "inputs.json"), encoding="utf-8"))
    summ = json.load(io.open(os.path.join(d, "summary.json"), encoding="utf-8"))
    rows = collections.defaultdict(list)
    for line in io.open(os.path.join(d, "samples.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        rows[r["scenario"]].append(r)
    rng = random.Random(0)
    out = {}
    print("%-22s %4s %4s | %-17s | %-17s | %-13s" % ("scenario", "tilt", "max", "rougeL tilt/vv", "4gram tilt/vv", "prefix tilt/vv"))
    for name in sorted(rows, key=lambda n: inputs[n]["variation"]):
        T = inputs[name]["logittilt_ids"]
        S = rows[name]
        scores = summ[name]["scores"]
        sims = [{"sample": s["sample"], "score": scores[s["sample"] - 1], "rougeL": rougeL(T, s["ids"]),
                 "ng4": ng(T, s["ids"]), "prefix": prefix(T, s["ids"])} for s in S]
        pairs = [rng.sample(range(len(S)), 2) for _ in range(300)]
        vv = [(rougeL(S[i]["ids"], S[j]["ids"]), ng(S[i]["ids"], S[j]["ids"]), prefix(S[i]["ids"], S[j]["ids"]))
              for i, j in pairs]
        best = max(sims, key=lambda x: x["rougeL"])
        top = max(sims, key=lambda x: (x["score"], x["rougeL"]))
        out[name] = {"sims": sims, "vv_rougeL_median": st.median(x[0] for x in vv),
                     "vv_rougeL_p95": sorted(x[0] for x in vv)[int(.95 * len(vv))],
                     "nearest": {**best, "text": S[best["sample"] - 1]["text"]},
                     "highest_score": {**top, "text": S[top["sample"] - 1]["text"]},
                     "logittilt_reply": inputs[name]["logittilt_reply"]}
        print("%-22s %4s %4d | %.2f max / %.2f med | %.2f max / %.2f med | %3d max / %2.0f med" % (
            name, summ[name]["logittilt_turn1"], summ[name]["max"],
            best["rougeL"], st.median(x[0] for x in vv),
            max(x["ng4"] for x in sims), st.median(x[1] for x in vv),
            max(x["prefix"] for x in sims), st.median(x[2] for x in vv)))
    json.dump(out, io.open(os.path.join(d, "similarity.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
