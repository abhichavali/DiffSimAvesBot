#!/usr/bin/env bash
# GPU jobs on NCSA Delta: send a snapshot of this checkout, queue it with Slurm, watch it, fetch what it wrote.
#
#   opt/delta.sh login                                  # prints the ssh command YOU run once (password + Duo); the rest reuse that connection
#   opt/delta.sh setup                                  # once, and after a dependency change: Python 3.11 + CUDA jax on Delta
#   opt/delta.sh submit NAME [options] -- COMMAND       # queue COMMAND, run from the repo root with $OUT = where to write results
#        -t 4:00:00   time limit          -g 1          GPUs (each comes with 16 cores, 60 GB)
#        -i PATH      also send this git-ignored path (a design in opt/runs_*); repeatable
#        -a JOB       start only after JOB succeeded; its results are in ../JOB/out
#        -p QUEUES    comma-separated, the first free one is used. Default gpuA40x4,gpuA100x4. "-preempt" ones (gpuA40x4-preempt, gpuA100x4-preempt)
#                     cost half but may stop and restart the job: only for a command that resumes from $OUT. gpuA40x4-interactive: tests, 1 h, 1 job
#   opt/delta.sh jobs                                   # queued, running and recent jobs, and the GPU hours left
#   opt/delta.sh log JOB [LINES]                        # the end of its log
#   opt/delta.sh fetch JOB                              # its results -> opt/runs_delta/JOB (works while it runs)
#   opt/delta.sh cancel JOB
#
# JOB = the name you gave it. Quote COMMAND in single quotes so that $OUT is read on Delta:
#   opt/delta.sh submit hover0 -t 6:00:00 -i opt/runs_vec/r13 -- '.venv/bin/python opt/mini/vec_learn.py opt/runs_vec/r13 --v 0 --out $OUT'
# Environment: DELTA (user@host), DELTA_ACCOUNT. Everything lives in ~/diffsim on Delta: env/ (Python), jobs/NAME/ (code, log.txt, out/).
set -euo pipefail
DELTA=${DELTA:-achavali@login.delta.ncsa.illinois.edu}; ACCOUNT=${DELTA_ACCOUNT:-bkos-delta-gpu}
cd "$(dirname "$0")/.."
SKIP=(--exclude .git --exclude .venv --exclude __pycache__ --exclude 'opt/runs*' --exclude '*.log' --exclude ./out --exclude ./build
      --exclude .tokensave --exclude .gui_plot_cache --exclude ./paper --exclude .claude --exclude '.env*' --exclude .DS_Store
      --exclude ./docs --exclude ./meeting_logbooks --exclude ./prompts --exclude ./MUJOCO_LOG.TXT)

usage() { sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//'; exit "${1:-0}"; }
delta() { ssh -o BatchMode=yes -o ProxyCommand=false "$DELTA" "$@"; }      # only ever through the open login: a new one would need Duo
name() { [[ "${1:-}" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo "a job name is letters, digits, _ . -  (got '${1:-}')" >&2; exit 2; }; echo "$1"; }
pack() { COPYFILE_DISABLE=1 tar --no-xattrs -czf - "$@"; }

cmd=${1:-help}; shift || true
case $cmd in help|-h|--help) usage;; login)
  echo "Run this yourself, log in, and leave it open:"; echo "  ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/sockets/%r@%h-%p -o ControlPersist=24h $DELTA"; exit;; esac
ssh -O check "$DELTA" 2>/dev/null || { echo "Not logged in to Delta. See: opt/delta.sh login" >&2; exit 1; }

case $cmd in
setup)
  pack pyproject.toml uv.lock | delta 'set -e; umask 077; mkdir -p ~/diffsim/env ~/diffsim/jobs; tar xzf - -C ~/diffsim/env; cd ~/diffsim/env
    command -v ~/.local/bin/uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
    export PATH=$HOME/.local/bin:$PATH; uv sync -q --python 3.11
    uv pip install -q "jax[cuda12]==$(.venv/bin/python -c "import jax; print(jax.__version__)")"
    .venv/bin/python -c "import jax, mujoco; print(\"ready: jax\", jax.__version__, \"mujoco\", mujoco.__version__)"';;
submit)
  job=$(name "${1:-}"); shift; time=4:00:00 gpus=1 part=gpuA40x4,gpuA100x4 after= extra=()
  while [[ $# -gt 0 && $1 != -- ]]; do
    case $1 in -t) time=$2;; -g) gpus=$2;; -p) part=$2;; -a) after=$(name "$2");; -i) [[ -e $2 ]] || { echo "no such path: $2" >&2; exit 2; }; extra+=("$2");;
      *) echo "unknown option $1" >&2; exit 2;; esac; shift 2
  done
  [[ $# -gt 1 ]] || { echo "nothing to run: end with -- 'COMMAND'" >&2; exit 2; }; shift
  delta "umask 077; test -d ~/diffsim/env/.venv || { echo 'run opt/delta.sh setup first' >&2; exit 1; }
         mkdir ~/diffsim/jobs/$job 2>/dev/null || { echo 'the job name $job is taken' >&2; exit 1; }"
  pack "${SKIP[@]}" . | delta "tar xzf - -C ~/diffsim/jobs/$job"
  [[ ${#extra[@]} -eq 0 ]] || pack "${extra[@]}" | delta "tar xzf - -C ~/diffsim/jobs/$job"
  { cat <<JOB
#!/bin/bash
#SBATCH --job-name=$job --account=$ACCOUNT --partition=$part --time=$time
#SBATCH --nodes=1 --ntasks=1 --gpus-per-node=$gpus --cpus-per-task=$((16 * gpus)) --mem=$((60 * gpus))g --output=log.txt --open-mode=append --requeue
JOB
    cat <<'JOB'
export OUT=$PWD/out PYTHONPATH=src PYTHONUNBUFFERED=1 MUJOCO_GL=disabled CC=gcc JAX_COMPILATION_CACHE_DIR=$HOME/diffsim/jax_cache
export LD_LIBRARY_PATH=$(find $HOME/diffsim/env/.venv/lib/python3.*/site-packages/nvidia -path '*/lib' -type d | paste -sd:)
echo "$(date) $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd,)"; trap 'c=$?; echo "$(date) exit $c"' EXIT
set -eo pipefail
JOB
    printf '%s\n' "$*"; } | delta "cd ~/diffsim/jobs/$job && mkdir -p out && ln -s ~/diffsim/env/.venv .venv && cat > job.sh
         ${after:+[ -f ../$after/id ] || { echo 'no job named $after' >&2; exit 1; \}}
         sbatch --parsable ${after:+--dependency=afterok:\$(cat ../$after/id) --kill-on-invalid-dep=yes} job.sh > id && echo \"queued $job as \$(cat id)\"";;
jobs)
  delta 'squeue -u $USER -o "%.10i %.24j %.10T %.11M of %.11l  %R"; echo; echo "last 2 days:"
    sacct -X -n -S now-2days -o JobID%10,JobName%24,State%12,Elapsed%11,ExitCode; accounts 2>/dev/null | grep -- -gpu | awk "{print \$2 \" GPU hours left in \" \$1}"';;
log) job=$(name "${1:-}"); delta "tail -n ${2:-40} ~/diffsim/jobs/$job/log.txt";;
fetch)
  job=$(name "${1:-}"); mkdir -p "opt/runs_delta/$job"
  delta "cd ~/diffsim/jobs/$job && tar czf - \$(ls -d log.txt job.sh out 2>/dev/null)" | tar xzf - -C "opt/runs_delta/$job"; ls -l "opt/runs_delta/$job/out";;
cancel) job=$(name "${1:-}"); delta "scancel \$(cat ~/diffsim/jobs/$job/id) && echo cancelled $job";;
*) echo "unknown command $cmd" >&2; usage 2;;
esac
