#!/usr/bin/env bash
# TD versus FD greybody factor (Appendix D): Kerr and Schwarzschild, extraction radius, resolution, injection radius, bandwidth, probe
set -euo pipefail
cd "$(dirname "$0")/code"
python greybody_td_test.py --tag K150
python greybody_td_test.py --tag K300 --td-domain -150 450 --far 300 --T 450
python greybody_td_test.py --tag S150 --remnant-chi 0.0
python greybody_td_test.py --tag S300 --remnant-chi 0.0 --td-domain -150 450 --far 300 --T 450
python greybody_td_test.py --tag K150_drs025 --drs 0.025
python greybody_td_test.py --tag K150_rinj100 --rs-inj 100 --td-domain -150 450 --far 250 --T 450
python greybody_td_test.py --tag K150_sig12 --sig 12 --w0 0.545 --T 400
python greybody_td_test.py --tag K150_hor50 --hor -50
