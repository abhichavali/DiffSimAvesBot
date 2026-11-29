#!/bin/sh
# free-lowtorque command flight, round 1: the --preset fast recipe without the free-hover edge trims.
set -e
cd /workspace/DiffSimAvesBot
export LD_LIBRARY_PATH=$(find $PWD/.venv/lib/python3.*/site-packages/nvidia -path '*/lib' -type d | paste -sd:)
export JAX_COMPILATION_CACHE_DIR=$PWD/.jax_cache
D=designs/hummer/free-lowtorque
P=".venv/bin/python opt/hover_cmd.py --tg $D/shoulder.tg --control $D/control.tg"
$P learn --out opt/runs_cmd/lt2 --lin-rigid-rotation --tilt-maps 15 --climb-gain reg --climb-speeds 0.3 0.6 \
  --climb-chatter-max 1000 --climb-refit --climb-window 6 20 --v-op-h 0.5 --v-op-rev 0.6 --v-op-up 0.35 --v-op-down 0.6 \
  --rate-beats-z 6 --ilc-iters 1 --ilc-carry 1 --carry-ok-update --carry-dither 0 --call-beats 20 --window 10 20 \
  --pass-ramp-beats 8 --batch 384
