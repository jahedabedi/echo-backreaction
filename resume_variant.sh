#!/usr/bin/env bash
# finish a variant whose stages 1-6 completed:  ./resume_variant.sh NAME
set -euo pipefail
cd "$(dirname "$0")/code"; N=$1; O=../runs/$N; mkdir -p $O/figs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python backreaction_detectability.py --npz $O/echo_spectra.npz --params $O/params_for_backreaction.json --out $O/backreaction --tau0 -4.0 --wlen 8.0 > $O/stage7.log 2>&1
python backreaction_dip_figures.py --out $O --figdir $O/figs > $O/dip.log 2>&1
python summarize_numbers.py --out $O --figdir $O/figs > $O/numbers.txt 2>&1
python robustness_checks.py --out $O --figdir $O/figs > $O/robust.log 2>&1
echo done $N
