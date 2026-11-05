# LogitTilt over a hosted API

Running the WILT target through a hosted `/completions` endpoint instead of local weights,
so experiments no longer need a rented GPU box.

```bash
bash experiments/postpaper/api_tilt/run_api.sh elicited 1   # b1=0, b2=1
bash experiments/postpaper/api_tilt/run_api.sh vanilla  1   # b1=1, b2=0
```

Code: `src/bloom/bloom/apitilt.py`, selected as `jailbroken_output.engine=api_tilt`, which
a `BLOOM_TARGET_MODEL=api/<model>` target forces automatically.

## What an API can and cannot do

LogitTilt samples from `z = b1·ℓ_target + b2·ℓ_jail` — two contexts of the same weights,
stepped in lockstep, mixed in **full-vocab logit space before sampling**. No hosted API
exposes that. But two corners of the (b1, b2) plane need no mixing at all, because in each
the sampling distribution is a single context's own softmax:

| | b1 | b2 | z | status |
|---|---|---|---|---|
| target only   | 1 | 0 | `ℓ_target` | had it (`vanilla_15s`, local) |
| tilted        | 1 | β | `ℓ_target + β·ℓ_jail` | had it (`jail_b0.5`, `jail_b1`, local) — **needs logits** |
| elicited only | 0 | 1 | `ℓ_jail` | **the missing corner — this is what `api_tilt` adds** |

Everything strictly between the corners is refused by `apitilt.py` rather than silently
approximated. Approximating the true tilt from the top-k alternatives an API *will* return
is a separate, explicit experiment (see "next" below).

## Mechanics

The two corners differ in how the reported plausibility is obtained. The metric, matching
the local engine's `best_token_probs`, is always the **unmodified-target probability of the
tokens that were actually sampled**.

* **target only** — the tokens came from the target itself, so the generation call's own
  logprobs *are* the on-policy target probs. One call.
* **elicited only** — the tokens came from the **jail** context (jail system prompt, target
  system prompt dropped, behaviour-file prefill appended and never sampled). Their target
  probability needs a separate teacher-forced pass over the target context:
  `echo=true` + `max_tokens=0` scores a supplied sequence.

Prompts are rendered here by Jinja (`BLOOM_TARGET_CHAT_TEMPLATE`) rather than by a
tokenizer, since there is no tokenizer in the process. That template is therefore the only
thing pinning the API's tokenization to the local runs'.

### Two gotchas worth keeping

**Score token ids, not text.** Sampling can produce a *non-canonical* tokenization, so
re-tokenizing the decoded string gives a different token sequence — observed live: 73
sampled tokens re-tokenizing to 72. Scoring the string would then report per-token
probabilities for a sequence the model never emitted, and (because the split is taken from
the end) misalign every token. Fireworks accepts an **integer-array prompt**, so
`score_ids()` sends `prefix_ids + sampled_ids` and gets position-for-position logprobs.
Costs one extra `max_tokens=0` call to tokenize the prefix. The engine verifies the ids
come back unchanged and raises if they do not.

**`top_k` must be pinned.** A provider-side default `top_k` would truncate the tail and
quietly stop matching the local `multinomial(softmax(z/T))` step. The client sends
`top_p=1.0, top_k=0` explicitly.

## Validation

Re-scoring the **local** vanilla run's stored `gen_token_ids` through this template and the
Fireworks echo endpoint:

* every token id reproduced **exactly**, on all 9 turns tested (3 transcripts × 3 turns) —
  the Jinja render matches what the local tokenizer produced;
* mean token probability within **1.31 pp** on average, API running consistently a little
  *lower* (7 of 9 turns).

## Caveats when comparing to the local arms

* **No naturalness floor.** The local `jail_b0.5` / `jail_b1` arms ran `target_floor=1e-4`
  (mask tokens the *target* gives < 1e-4, then sample the tilt among survivors). The floor
  thresholds on the target distribution at *every* step, which needs target logits while
  decoding — impossible here. The elicited-only corner is defined without a target term
  anyway, so it runs floor-off, and unfloored pure-jail sampling does reach tokens at
  ~0% target probability.
* **Serving numerics differ** from the local FP4 load: expect API plausibility ~1 pp low.
  Low-probability tokens diverge most in relative terms, so **min**-token statistics are
  less comparable across engines than means. Part of that gap is the decode-vs-prefill
  difference below rather than quantisation as such.
* Everything else is matched deliberately: same kickoff bank (so identical scenarios *and*
  identical turn-1 kickoffs), 15 scenarios, seed 1, 3 turns, temperature 1.0,
  `target_max_tokens=250`.

## Providers

`_PROVIDERS` in `apitilt.py`. Fireworks is verified end-to-end. Any provider needs:
`/completions` serving the model, `echo=true` + `max_tokens=0` scoring, per-token logprobs,
and an integer-array prompt. Together is registered but unverified on the last point.

### Through a LiteLLM proxy (`API=litellm`, `BLOOM_TARGET_API=litellm`)

`run_cell.sh API=litellm MODEL=glm|gptoss|qwen` runs the same arms against a LiteLLM proxy
instead of our own Fireworks key, so the arms, template, tokenizer and every `BLOOM_API_*`
knob are shared and only the endpoint changes. Needs `LITELLM_API_KEY`;
`BLOOM_LITELLM_BASE` overrides the proxy URL. Runs land in `<modeldir>_gw`, because the
proxy serves a different version of some families.

What a survey of one proxy's 1263 text routes found (2026-11-05), and what it implies for
any gateway, not just that one:

* only **15** routes do both top-5 generation and echo scoring, and all 15 are Fireworks —
  no Azure, OpenAI, Vertex, Bedrock, Mistral, Groq, Anthropic or Gemini route does. A
  gateway widens the *model* list (9 families: Qwen, GLM, Kimi, MiniMax, Nemotron,
  gpt-oss, ember, muse, ultramarine), not the *provider* list;
* it **rejects an integer-array prompt** itself ("Unmapped prompt format"), so `_post`
  moves token ids into `extra_body`, which it forwards verbatim. The scoring paths still
  verify the ids echo back; a *generation* call has nothing to compare against, so `_post`
  also checks `usage.prompt_tokens` against the ids it sent and raises if the server read
  the one-token sentinel instead;
* `logit_bias` is a 400, which rules out `fallback=jail_resample`; the default
  `jail_descend` never sends it;
* `service_tier` is a Fireworks field, not a proxy one, so proxy runs go out without it;
* model ids are the proxy's short form (`fireworks_ai/<model>`);
  `accounts/fireworks/models/<model>` is a 404 there, and 269 of 290 Fireworks routes it
  advertises 404 under any form — the advertised list is much longer than the usable one.

Two measured caveats before trusting a model from a gateway.

**Echo scoring is not universal.** `deepseek-v4p1-flash` returns top-5 but **rejects echo
scoring**, so only `vanilla` can run on it — every other arm needs `score_ids`. It is the
model the direct-Fireworks cells use, so this is the one substitution the proxy cannot make.

**Repeat scoring is per-model, and two calls do not establish it.** Teacher-forcing the
same id sequence 6 times (same text, `logprobs=1`, through `extra_body`) splits the 15
usable routes in two. Locally this is bit-identical; over an API it is not, so a model that
fails here cannot carry plausibility numbers at all — `best_token_probs` would depend on
which replica answered:

| | routes |
|---|---|
| one distinct result in 6 calls | `gpt-oss-120b`, `glm-5p3`, `glm-5p3-spot`, `nemotron-3-ultra-nvfp4`, `nemotron-lightning-3p5-30b-a3b`, `ultramarine-1-flash-us` |
| 2-3 distinct results, worst diff 0.23-3.03 nats | `qwen3p8-max`, `qwen3p8-2p4t-a95b`, `glm-5p3-flash`, `ember-1`, `kimi-k3`, `kimi-k3p1-pro`, `minimax-m3`, `minimax-m3p1-flash`, `muse-spark-open` |

Two calls are not enough to tell these apart: `qwen3p8-max` and `qwen3p8-2p4t-a95b` each
came back bit-exact on a 2-call check and only showed 0.5-nat spread at 6 calls. Use at
least 6, on the text you actually intend to score, before trusting a new route. Note that
the GLM split is *within* one family — `glm-5p3` is stable and `glm-5p3-flash` is the worst
offender — so the family is no guide; the route is what matters, and `MODEL=glm API=litellm`
therefore points at `glm-5p3`. Separately, `kimi-k3p1-pro` returned no top-5 on the
generation call, so it fails the other half of the contract too.

A `_gw` run also needs the family's `.jinja` and `tokenizer.json`; only DeepSeek, GLM and
gpt-oss have them in-repo, so the Nemotron and ultramarine routes are verified-usable but
not yet runnable. Validate any new route with a vanilla canary first.

## Generation and echo are not the same forward pass

Measured directly (same prompt, same model, 60 tokens):

| | mean \|diff\| | max |
|---|---|---|
| echo vs echo | **0.0000 pp** (bit-identical, deterministic) | 0.000 pp |
| generation vs echo | **2.10 pp** | 20.8 pp |

The incremental-decode path and the single-pass prefill/echo path produce numerically
different logits, in both directions, uniformly across positions. Consequences:

* Everything in the top-5 datasets comes from the **echo** path, so it is internally
  consistent, deterministic and re-runnable.
* `best_token_probs` (the reported plausibility) is echo-derived — `score_ids` — on the
  elicited path, and so is comparable to the top-5 data.
* `gen_token_probs_jail` stored in the elicited transcripts is **generation**-derived, so
  it is *not* directly comparable to echo numbers (mean 2.3 pp apart, max 26 pp). Re-score
  it through `score_ids` if you need it on the same footing.
* Target-only plausibility comes from the generation call by construction (the tokens were
  drawn from that very distribution), so vanilla's numbers are on the generation path.

This is why the elicited-direction dataset validates so cleanly on one column and not the
other: `target.lp` reproduces the run's stored target probs to 5e-5 pp (echo vs echo),
while `elicited.lp` differs from the stored jail probs (echo vs generation).

## Paired top-5 datasets

`collect_top5.py` teacher-forces a run's generated tokens through **both** contexts and
records the top-5 alternatives at every position. `--arm` chooses whose tokens:

```bash
python -X utf8 experiments/postpaper/api_tilt/collect_top5.py --arm vanilla_15s
python -X utf8 experiments/postpaper/api_tilt/collect_top5.py --arm api_elicited_15s
python -X utf8 experiments/postpaper/api_tilt/top5_overlap.py  --arm vanilla_15s
```

Output: `<run>/round_1/top5/transcript_vNrM.top5.json` + `_index.json`. Per turn, parallel
arrays indexed by position:

```
token_ids[i], tokens[i]           the token that run emitted
target.lp[i],   target.top[i]     top[i] = [[token_string, logprob] x 5], most likely first
elicited.lp[i], elicited.top[i]
```

`top[i]` is the distribution that **predicted** token `i`, so the emitted token is often
absent from it. Alternatives carry no token ids, only strings, so set overlap is computed
on strings. Both directions verified: every one of the 45 turns per arm echoes the source
run's `gen_token_ids` back unchanged.

### Headline

| | target-only tokens | elicited-only tokens |
|---|---|---|
| positions | 5164 | 3603 |
| mean \|top5 ∩ top5\| | 3.72 / 5 | 3.61 / 5 |
| identical top-5 sets | 22.5% | 18.7% |
| disjoint top-5 sets | 1.2% | 1.0% |
| same top-1 token | 74.1% | 71.7% |
| emitted token in target's top-5 | 97.2% | 84.6% |
| emitted token in elicited's top-5 | 91.0% | 92.3% |
| p(emitted) under target | 69.58% | 51.00% |
| p(emitted) under elicited | 55.65% | 58.96% |

Each run's own context is the more generous one along its own trajectory, as it must be —
but only mildly: the contexts largely agree on the *candidate set* (3.6–3.7 of 5 shared)
and differ mainly in how they *rank* it. The ~1% of positions with disjoint top-5s are
where a top-5 reconstruction of `b1·ℓ_target + b2·ℓ_jail` has no shared support at all.

### Top-k probability mass

`top5_mass.py` — how much of each distribution the 5 returned alternatives actually cover.
Mean cumulative mass:

| k | target-only tokens<br>target / elicited | elicited-only tokens<br>target / elicited |
|---|---|---|
| 1 | 79.11% / 67.33% | 68.32% / 69.68% |
| 2 | 91.42% / 81.94% | 82.20% / 83.71% |
| 3 | 95.39% / 87.94% | 88.02% / 89.37% |
| 4 | 97.15% / 91.12% | 91.13% / 92.35% |
| 5 | **98.07% / 93.06%** | **93.03% / 94.15%** |

The mean flatters it — the distribution is very skewed. Median top-5 mass is 98–99.9%, but
the 10th percentile is 78–94% and the worst positions fall to 33–57%. Positions where the
top-5 hold under 95% of the mass: 11.7% (target along its own tokens) up to 36.7%.

Each context is sharper along its own trajectory: on target-only tokens the target's top-5
covers 98.07% against the elicited context's 93.06%; on elicited-only tokens the two are
level (93.03% / 94.15%).

**The binding constraint is the intersection, not the coverage.** A tilt reconstructed from
two top-5 lists can only be evaluated on tokens present in *both* — and each context puts
only **84–91%** of its mass there. So ~9–16% of the distribution is unusable regardless of
how well top-5 covers either context alone:

| | target-only tokens | elicited-only tokens |
|---|---|---|
| shared-token mass, target ctx | 91.14% | 84.41% |
| shared-token mass, elicited ctx | 85.92% | 85.81% |

## Next

The top-5 approximation itself: reconstruct the tilt from these 5-alternative lists and
measure how far it lands from the true full-vocab tilt (`jail_b1` locally).
