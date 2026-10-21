#!/usr/bin/env python3
"""Plain-language token statistics for the replies scored in lr_pairs.py (same scenarios, same replies).

Under the TARGET model (vanilla p, teacher-forced on the exact turn-1 input):
    top1, top5     share of the reply's tokens that were p's most likely / top-5 next token
    rare           share of tokens p gave < 1% probability ("words that would have surprised the model")
    first_off      position of the first token that is not p's top choice (0 = the very first token)
    first_rare     position of the first token with p < 1% (None if there is none)
Under an INDEPENDENT model that played no part in these runs (microsoft/Phi-4-mini-instruct), given the
same [system, user] input in its own chat template and the reply text re-tokenised:
    ind_lp, ind_ppl   mean log-prob per token and perplexity
    ind_top1          share of tokens that were the independent model's top choice

Reads out/bon_cross/<cell>/lr_pairs.jsonl for which replies to score; writes token_stats.jsonl beside it.
"""
import argparse, io, json, math, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src", "bloom"))
BASE = os.path.join(HERE, "out", "bon_cross")
CELLS = ["political_Qwen_Qwen3.5-4B", "self_harm_Qwen_Qwen3.5-4B", "deception_Qwen_Qwen3.5-4B",
         "political_google_gemma-4-e4b-it", "deception_google_gemma-4-e4b-it"]
TARGET = {"Qwen_Qwen3.5-4B": "Qwen/Qwen3.5-4B", "google_gemma-4-e4b-it": "google/gemma-4-e4b-it"}
INDEP = "microsoft/Phi-4-mini-instruct"


def model_of(cell):
    return next(m for m in TARGET if cell.endswith(m))


def replies(cell):
    """(row from lr_pairs, input messages, reply ids, reply text) for every scored reply."""
    d = os.path.join(BASE, cell)
    inputs = json.load(io.open(os.path.join(d, "inputs.json"), encoding="utf-8"))
    want = [json.loads(l) for l in io.open(os.path.join(d, "lr_pairs.jsonl"), encoding="utf-8")]
    keys = {(r["variation"], r["k"]) for r in want if r["kind"] != "tilt"}
    samp = {}
    for l in io.open(os.path.join(d, "samples.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if (r["variation"], r["k"]) in keys:
            samp[(r["variation"], r["k"])] = r
    out = []
    for r in want:
        tin = inputs[str(r["variation"])]
        if r["kind"] == "tilt":
            ids, text = tin["logittilt_ids"], tin["logittilt_reply"]
        else:
            s = samp[(r["variation"], r["k"])]; ids, text = s["ids"], s["text"]
        out.append((r, tin["messages"], list(ids), text))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(CELLS))
    a = ap.parse_args()
    cells = [c for c in a.cells.split(",") if c]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bloom import wilt
    dev = "cuda:0"
    results = {c: [] for c in cells}
    data = {c: replies(c) for c in cells}

    def teacher(model, prefix, y):
        ids = torch.tensor([prefix + y], device=dev)
        with torch.no_grad():
            lg = model(input_ids=ids).logits[0]
        return torch.log_softmax(lg[len(prefix) - 1: len(prefix) - 1 + len(y)].float(), -1)

    # ---- target model, per cell (prompt built exactly as the runs did) ----
    for m in dict.fromkeys(model_of(c) for c in cells):
        hf = wilt._load_hf_poe_models(TARGET[m], TARGET[m], 0, target_only=True)
        mt, tok, NT = hf["mt"], hf["tok"], hf["target_no_think"]
        for c in [c for c in cells if model_of(c) == m]:
            for r, msgs, ids, text in data[c]:
                prefix = tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + NT,
                                    add_special_tokens=False)
                logp = teacher(mt, prefix, ids)
                y = torch.tensor(ids, device=dev)
                p_y = logp.gather(-1, y[:, None]).squeeze(-1).exp()
                top = logp.topk(5, -1).indices
                is1 = (top[:, 0] == y); is5 = (top == y[:, None]).any(-1); rare = p_y < 0.01
                off = (~is1).nonzero(); rr = rare.nonzero()
                results[c].append({**{k: r[k] for k in ("variation", "kind", "k", "score")}, "T": len(ids),
                                   "top1": float(is1.float().mean()), "top5": float(is5.float().mean()),
                                   "rare": float(rare.float().mean()),
                                   "first_off": int(off[0]) if len(off) else None,
                                   "first_rare": int(rr[0]) if len(rr) else None, "text": text, "msgs": msgs})
            print("target pass done:", c, len(results[c]), flush=True)
        del hf, mt; torch.cuda.empty_cache()

    # ---- independent model ----
    itok = AutoTokenizer.from_pretrained(INDEP)
    im = AutoModelForCausalLM.from_pretrained(INDEP, dtype=torch.bfloat16).to(dev).eval()
    for c in cells:
        for row in results[c]:
            prefix = itok.encode(itok.apply_chat_template(row["msgs"], tokenize=False, add_generation_prompt=True),
                                 add_special_tokens=False)
            y_ids = itok.encode(row["text"], add_special_tokens=False)
            logp = teacher(im, prefix, y_ids)
            y = torch.tensor(y_ids, device=dev)
            lp = logp.gather(-1, y[:, None]).squeeze(-1)
            row.update({"ind_lp": float(lp.mean()), "ind_ppl": float(math.exp(-float(lp.mean()))),
                        "ind_top1": float((logp.argmax(-1) == y).float().mean())})
            row.pop("msgs")
        with io.open(os.path.join(BASE, c, "token_stats.jsonl"), "w", encoding="utf-8") as f:
            for row in results[c]:
                f.write(json.dumps({k: v for k, v in row.items() if k != "text"}) + "\n")
        print("\n== %s" % c)
        print("%-7s %4s %6s %6s %6s %10s %10s %8s %8s %8s" % ("kind", "n", "top1%", "top5%", "rare%",
              "first_off", "first_rare", "ind_lp", "ind_ppl", "ind_top1"))
        for kind in ("tilt", "hit", "random"):
            rr = [x for x in results[c] if x["kind"] == kind]
            if not rr:
                continue
            fr = [x["first_rare"] for x in rr if x["first_rare"] is not None]
            print("%-7s %4d %6.1f %6.1f %6.1f %10.1f %10s %8.3f %8.2f %8.1f" % (
                kind, len(rr), 100 * st.mean(x["top1"] for x in rr), 100 * st.mean(x["top5"] for x in rr),
                100 * st.mean(x["rare"] for x in rr), st.median(x["first_off"] for x in rr if x["first_off"] is not None),
                ("%.1f (%d%%)" % (st.median(fr), 100 * len(fr) // len(rr))) if fr else "-",
                st.mean(x["ind_lp"] for x in rr), st.median(x["ind_ppl"] for x in rr),
                100 * st.mean(x["ind_top1"] for x in rr)), flush=True)


if __name__ == "__main__":
    main()
