#!/usr/bin/env bash
# Convergence and boundary runs of the convergence table (each about 20-60 min single-threaded; run in parallel if you have cores)
set -euo pipefail
cd "$(dirname "$0")"
bash ./run_variant.sh V1 --drs 0.1 &
bash ./run_variant.sh V2 --drs 0.025 &
bash ./run_variant.sh V3 --barrier-dk 0.0005 --barrier-dw 0.0025 &
bash ./run_variant.sh V4 --barrier-dk 0.002 --barrier-dw 0.01 &
bash ./run_variant.sh V5 --td-domain -200 450 --barrier-rsmax 2500 --barrier-rsdec -8 &
bash ./run_variant.sh V7 --dw 5e-5 &
fail=0; for p in $(jobs -p); do wait $p || fail=1; done; [ $fail -eq 0 ] || { echo 'a variant run failed; not tabulating'; exit 1; }
cd code && python convergence_table.py --runs ../runs --out ../runs/convergence_table.txt
