#!/usr/bin/env bash
# Nominal run (v5 headline results): TD Teukolsky packet, exact barrier grid, survivor, detectability for both surfaces -> runs/V0
# about 25 min on a laptop (single-threaded).  Then: ./run_convergence.sh, ./run_greybody_tests.sh, ./build_v5.sh
set -euo pipefail
cd "$(dirname "$0")"
bash ./run_variant.sh V0
bash ./resume_variant.sh V0      # robustness_checks.py (Table I, III, Fig. 4) and summaries
