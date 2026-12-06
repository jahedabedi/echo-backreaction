#!/usr/bin/env bash
# Convergence / bracket variant:  ./run_variant.sh NAME [pipeline options...]   -> runs/NAME/
set -euo pipefail
cd "$(dirname "$0")/code"
N=$1; shift; O=../runs/$N; mkdir -p $O/figs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python kerr_echo_pipeline.py --approximant IMRPhenomT --ramp-centre 0 --ramp-length 8 --out $O "$@" > $O/pipeline.log 2>&1
python backreaction_dip_figures.py --out $O --figdir $O/figs > $O/dip.log 2>&1
python summarize_numbers.py --out $O --figdir $O/figs > $O/numbers.txt 2>&1
echo done $N
