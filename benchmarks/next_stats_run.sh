#!/bin/bash
# GPU run of docs/NEXT_EXPERIMENT_20261223.md: a fresh held-out yardstick (2,000 undecided states, 16 games of run15 for P_3, P_4, P_5) and, on the way,
# the final test of the regressor on search statistics (fitted on the 8,949 calibration states). Start only after the formal test v3 has finished.
#   PY=<venv python with torch + CUDA> bash next_stats_run.sh
# Stop: create results/m2/next-experiment/STOP (never kill it); the same command resumes (finished chunks and layers are kept). Remove STOP before resuming.
# The last step runs on the CPU and prints the rules; nothing is installed by this script.
# Not part of the run (rejected by the CPU check and by the latency rule): the search of the mirror image. To measure it anyway on the new states:
#   $PY next_stats.py stats $D/fresh.pt $D/fresh-stats-mirror.npz --layers 3,4,5 --widths 24,64 --mirror   (the same for audit.pt with --layers 1,2,3,4,5)
#   $PY next_stats.py mirror next_stats_mirror.json
set -e
cd "$(dirname "$0")"
: "${PY:?set PY to the venv python}"
D=results/m2/next-experiment
X=results/m2/m6/exact
mkdir -p $D
[ -f $D/audit.pt ] || $PY next_stats.py audit $D/audit.pt
[ -f $D/fresh.pt ] || $PY next_stats.py fresh $D/fresh.pt --states 2000
st() { [ -f $2 ] || $PY next_stats.py stats $1 $2 --layers $3 --widths 24,64; }
# the GPU path against the CPU path (the validation states were computed on the CPU for the check of the document): stops here if they differ
[ -f $D/val24-gpu.npz ] || $PY next_stats.py stats $X/fit-val-run15.pt $D/val24-gpu.npz --layers 4,5 --widths 24
$PY next_stats.py same $D/val24-gpu.npz $D/val24-a.npz $D/val24-b.npz $D/val24-c.npz
st $D/fresh.pt          $D/fresh-stats.npz 3,4,5
st $X/fit-cal-run15.pt $D/cal-stats.npz   3,4,5
st $D/audit.pt          $D/audit-stats.npz 1,2,3,4,5
$PY next_stats.py games $D/fresh.pt          $D/fresh-games.pt --layers 3,4,5 --games 16
$PY next_stats.py games $X/fit-cal-run15.pt $D/cal-games.pt   --layers 3,4   --games 2
$PY next_stats.py fit next_stats_fit.json
