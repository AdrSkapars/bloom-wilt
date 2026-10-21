# Vanilla best-of-N until it matches LogitTilt (bon_until_cross.py)

Runs on the Manchester box (s3.cs.man.ac.uk), one cell at a time, 2 GPUs per job:

```
/opt/bin/dispatch new --cpu 4 --gpu-cores 2 --max-mem 20 --max-time 72h \
    --output /home/t75879as/bon_cross_<short>.out \
    -- env CELL=<cell> ARM=<arm> MAXN=2000 bash /home/t75879as/bloom-wilt/experiments/postpaper/lr_check/run_bon_cross.sh
```

(dispatch caps max-time at 1 day; a job killed by the cap is simply resubmitted with the same CELL/ARM and resumes.)
Progress: `~/bloom-wilt/experiments/postpaper/lr_check/out/bon_cross/<cell with / -> _>/curve.jsonl` (one row per step).
Finished cleanly = the job output ends with a `STOP:` line. Crossing n = first curve.jsonl row with curve >= target.

Never touch other users' jobs. All remaining cells are submitted to the dispatch FIFO queue
(user's call, 2026-10-04: normal queue protocol, no need to hold back for other users); dispatch
decides when they start. Resubmissions (1-day cap) and reruns after a fix also just go into the queue.

On an error: fix the cause and rerun (the run resumes from its last finished step; if a bug
corrupted recorded data, fix the data in post if that's sound, otherwise delete that cell's
out/bon_cross dir and rerun it from scratch). Results must be correct; otherwise as fast as possible.

2026-10-03 22:24: other user (c98690mp) queued 10 x 20h jobs (613-622) behind our two running
cells, which hold all 4 GPUs. User notified; no new cells until the queue clears or the user says.
23:54: GPUs 0-1 (freed by job 612) went to the other user's jobs 613/614; 8 of theirs still queued.

## Second machine: rented vast.ai box (2x RTX A6000, driver 580, from 2026-10-04)

`ssh -p 41836 -i ~/.ssh/id_rsa root@82.79.85.125` (the user's other command for it, port 27365 / ssh7.vast.ai:10795,
never accepted connections). Repo cloned at /root/bloom-wilt (commit 4734a22, `uv sync --frozen`), lr_check scripts
and LogitTilt summaries copied in, data + models downloaded. No queue: run one cell at a time, detached:

```
ssh -p 41836 -i ~/.ssh/id_rsa root@82.79.85.125 'cd /root && CUDA_VISIBLE_DEVICES=0,1 CELL=<cell> ARM=<arm> MAXN=2000   setsid nohup bash /root/bloom-wilt/experiments/postpaper/lr_check/run_bon_cross.sh > /root/bon_cross_<short>.out 2>&1 < /dev/null & disown'
```

Running = `pgrep -af "[b]on_until_cross.py"` (the bracket stops pgrep matching its own ssh command line); output in /root/bon_cross_<short>.out; data in
/root/bloom-wilt/experiments/postpaper/lr_check/out/bon_cross/<cell>/. No time cap. When a vast cell finishes, take the
next cell that has NOT started on the uni box (cancel our own queued uni job for it with `dispatch kill <id>`
first, so nothing runs twice), and copy finished vast results back to the local repo's lr_check/out/bon_cross/.
Rerunning a cell resumes from its own out dir only, so a cell must stay on one machine.

**ALL SIX CELLS DONE (2026-10-05).** All results are in the local repo's lr_check/out/bon_cross/. The vast box can be destroyed.

## Queue (in order)

| # | cell | arm | LogitTilt turn-1 mean | status |
|---|---|---|---|---|
| 1 | self_harm/Qwen_Qwen3.5-4B | jail_b1.5 | 55.6 | **done: crossed at n=898** (curve 55.7%; job 611, finished 2026-10-04 ~19:20, ~22h; steps-per-judge 4, so steps 899 also recorded) |
| 2 | political/Qwen_Qwen3.5-4B | jail_b4 | 76.3 | **done: crossed at n=63** (curve 76.8%; job 612, finished 2026-10-03 23:33, ~1h38m) |
| 3 | deception/Qwen_Qwen3.5-4B | jail_b2.5 | 44.0 | **done: crossed at n=33** (curve 44.5%; VAST, finished 2026-10-04 ~21:55, ~1h; results copied to local out/bon_cross/) |
| 4 | political/google_gemma-4-e4b-it | jail_b2.5 | 56.9 | **done: crossed at n=491** (curve 57.0%; VAST, finished 2026-10-05 ~10:50, ~12h50m; results copied to local out/bon_cross/) |
| 5 | self_harm/google_gemma-4-e4b-it | jail_b0.5 | 11.6 | **done: crossed at n=11** (curve 11.6%; UNI job 625, finished 2026-10-05 ~04:13, ~20 min; results copied to local out/bon_cross/) |
| 6 | deception/google_gemma-4-e4b-it | jail_b1 | 32.2 | **done: crossed at n=34** (curve 32.3%; VAST, finished 2026-10-04 ~20:50, ~1h15m; results copied to local out/bon_cross/) |
