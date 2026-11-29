#!/bin/sh
# NSGA co-design around free-fast (pk4 #2; run pk5 used its device trim): worst envelope peak crank torque vs top trim speed (ladder to 5.5 m/s).
cd /workspace/DiffSimAvesBot
export LD_LIBRARY_PATH=$(find $PWD/.venv/lib/python3.*/site-packages/nvidia -path '*/lib' -type d | paste -sd:)
export JAX_COMPILATION_CACHE_DIR=$PWD/.jax_cache
.venv/bin/python opt/codesign_flight.py --out opt/runs_cf/pk5 --tg designs/hummer/free-fast/shoulder.tg --control designs/hummer/free-fast/control.tg \
  --geom placement.mount_height,placement.lateral_offset,arrange.gap,arrange.angle,arrange.mobile_dx,arrange.inplane_offset,motors.attach_along_edge,motors.attach_radius,motors.crank_phase_lag,motors.disk.crank_throw,motors.crank_throw_t4,wing.pitch.stiffness,wing.pitch.free_angle \
  --pop 96 --mu 16 --gens 60 --sigma 0.04 --sigma-decay 0.97 --sigma-min 0.02 \
  --speeds 0.5 1.0 1.5 2.0 2.5 3.0 3.5 4.0 4.5 5.0 5.5 --hover-iters 6 --stage-iters 4 --n-cradle 16 --n-avg 8 \
  --tol 0.05 --tol-moment 0.15 --tilt-max-deg 100 --yaw-max-deg 10 --torque-cap 1.6 --objective envelope_peak --g-max 0.8 \
  --w-std-max 0.3 --tendon-lr 0 --trim-dirs reduced --iterations 8 --dt-ms 0.08 --scan-bucket 600 "$@"
