#!/usr/bin/env python
"""Run kerr_echo_pipeline.py for every (l, m >= 0) mode of the multi-mode source in parallel (single-mode runs, stages 7-8 skipped),
then modes_survivor.py.  Usage (from code/): python run_modes.py [--model NRHybSur3dq8] [--jobs 11]"""
import os, sys, time, argparse, subprocess
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='NRHybSur3dq8'); ap.add_argument('--jobs', type=int, default=11); A = ap.parse_args()
MODES = [(2, 0), (3, 0), (2, 1), (3, 1), (2, 2), (3, 2), (4, 2), (3, 3), (4, 3), (4, 4), (5, 5)]
D = f'../runs/modes/{A.model}'; os.makedirs(D, exist_ok=True); src = f'../runs/modes/source_modes_{A.model}.npz'
t0 = time.time(); todo = list(MODES); live = {}
while todo or live:
    while todo and len(live) < A.jobs:
        l, m = todo.pop(0); log = open(f'{D}/L{l}M{m}.log', 'w')
        live[(l, m)] = subprocess.Popen([sys.executable, 'kerr_echo_pipeline.py', '--mode-file', src, '--ell', str(l), '--emm', str(m), '--skip-stages', '--reuse-barrier', '--progenitor-of', '../runs/V0', '--out', f'{D}/L{l}M{m}'], stdout=log, stderr=subprocess.STDOUT)
    for k, p in list(live.items()):
        if p.poll() is not None: print(f'L{k[0]}M{k[1]} exit {p.returncode} after {time.time() - t0:.0f} s', flush=True); live.pop(k)
    time.sleep(5)
subprocess.run([sys.executable, 'modes_survivor.py', '--modes', D, '--ref', '../runs/V0'], check=True)
