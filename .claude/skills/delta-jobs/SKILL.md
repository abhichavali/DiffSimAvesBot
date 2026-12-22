---
name: delta-jobs
description: Use when a job needs a GPU and the user has time on NCSA Delta (Slurm) - queueing training, tuning or MJX sweeps with opt/delta.sh, chaining jobs overnight, reading logs, fetching results, or checking the GPU hours left. Prefer it to renting a vast.ai box (gpu-box skill).
---

# Queue GPU jobs on NCSA Delta

`opt/delta.sh` does all of it; `opt/delta.sh help` lists every option. A job runs under Slurm, so it goes on when this
computer sleeps or the ssh connection drops.

## 1. Log in (the user does this)

Delta wants a password and a Duo approval. **Never type, ask for or store either.** If a command says "Not logged in to
Delta", run `opt/delta.sh login` and ask the user to run the ssh command it prints. Everything else reuses that connection.
It takes about 10 commands at a time, so submit and
cancel one after the other, not in parallel. When it closes, queued and running jobs are not affected; only watching and fetching need a new login.

## 2. Set up (once, and after a change to `uv.lock`)

`opt/delta.sh setup` installs Python 3.11 and CUDA jax into `~/diffsim/env`. All jobs share it: do not rerun it while jobs run.

## 3. Test, then queue

```bash
# a short test first: the interactive partition allows 1 h and starts sooner
opt/delta.sh submit hover0-test -p gpuA100x4-interactive -t 0:30:00 -i opt/runs_vec/r13 -- \
  '.venv/bin/python opt/mini/vec_learn.py opt/runs_vec/r13 --v 0 --schedule 4:2 --val-every 2 --out $OUT'
opt/delta.sh submit hover0 -t 6:00:00 -i opt/runs_vec/r13 -- \
  '.venv/bin/python opt/mini/vec_learn.py opt/runs_vec/r13 --v 0 --out $OUT'
# a chain: starts when hover0 has succeeded, and reads what it wrote
opt/delta.sh submit fly3 -a hover0 -t 6:00:00 -i opt/runs_vec/r13 -- \
  '.venv/bin/python opt/mini/vec_learn.py opt/runs_vec/r13 --v 3 --init ../hover0/out/gain.npz --out $OUT'
```

- **A job is a snapshot.** `submit` sends the working tree as it is now, uncommitted changes included. Later edits do not reach it.
- Git-ignored folders (`opt/runs*`), `.git`, `paper/`, `docs/`, `meeting_logbooks/`, `prompts/` and `.env*` are not sent. Send a design in `opt/runs_*` with `-i`.
- Write results to `$OUT`, and write them as you go. Quote the command in single quotes, or `$OUT` is empty.
- A name can be used once. Use a new one for a rerun (`hover0-b`).
- Use `.venv/bin/python`, never `uv run`: that drops the CUDA jax.
- Ask for the time the test suggests plus a margin: a job is killed at its limit. Hours are charged for the time used, per GPU,
  times the queue's factor: A100 1, A40 0.5, `-preempt` half of that, `-interactive` twice that.
- The queue can hold a job for days (2026-12-21: about 3,400 jobs ahead). Name every queue the job can use:
  `-p gpuA40x4,gpuA100x4,gpuA40x4-preempt,gpuA100x4-preempt`. A preempt queue may stop a job after 10 minutes and start its command again
  from the top: use it only for a command that goes on from what is in `$OUT` (`vec_learn.py` does).
- The interactive queues are for short tests only (Delta's rule), one job at a time. Do not chain a long run through them.
- One job uses one GPU unless its code spreads over several. Independent work (one speed each) is several jobs, not `-g 4`.

## 4. Watch and fetch

```bash
opt/delta.sh jobs            # queue, last 2 days, GPU hours left
opt/delta.sh log hover0 60
opt/delta.sh fetch hover0    # -> opt/runs_delta/hover0/{log.txt,job.sh,out/}; also works while it runs
opt/delta.sh cancel hover0
```

The last log line is `exit 0` when the command succeeded. A job that `-a` waits for a failed job is cancelled by Slurm.
Check a result on the CPU before you believe it (`opt/mini/vec.py fly`, `opt/verify_hover.py`).

## Where things are

`~/diffsim` on Delta: `env/` (Python), `jobs/NAME/` (the snapshot, `job.sh`, `log.txt`, `out/`, `id` = the Slurm id) and `jax_cache/`. It is in
the user's home (100 GB). `/projects/bkos` is shared with others on the allocation, so the code does not go there.
Old jobs stay until someone deletes them; ask the user first. `DELTA=user@host` and `DELTA_ACCOUNT` select another account.
