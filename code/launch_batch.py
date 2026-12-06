#!/usr/bin/env python
"""Launch a batch of kerr_echo_pipeline.py runs in parallel (single-threaded each): python launch_batch.py A|B|I|M [RUN ...]   (optional run names restrict the batch; A: default runs on the IMR remnant, progenitor solved by the pipeline; B: convergence and window variants; I: bracket runs on the hole before absorption, after A; M: the two generic spin templates chi_f = 0.727 and 0.84 that replace the GW150914-like and GW231123-like runs in the template grid of the massive-black-hole catalogues)"""
import os, sys, subprocess, json
os.chdir(os.path.dirname(os.path.abspath(__file__)))      # all paths below are relative to code/: the launcher can be started from any directory
from lalinference.imrtgr import nrutils as nr
from scipy.optimize import brentq
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
BASE = ['--approximant', 'IMRPhenomT', '--ramp-centre', '0', '--ramp-length', '8']
def tmpl(chi_t, q, mtot=65.0):
    x = brentq(lambda x: float(nr.bbh_final_spin_non_precessing_HBR2016(1.0, q, x, x)) - chi_t, -0.99, 0.99)
    m1 = mtot/(1 + q); return ['--source', f'{m1:.4f}', f'{q*m1:.4f}', f'{x:.4f}', f'{x:.4f}', '410', '--skip-stages']
TEMPLATES = {'T_chi0p40': (0.40, 0.8), 'T_chi0p55': (0.55, 0.8), 'T_chi0p65': (0.65, 0.8), 'T_chi0p78': (0.78, 0.8),
             'T_chi0p90': (0.90, 0.8), 'T_chi0p95': (0.95, 0.5)}
TEMPLATES_MBH = {'T_chi0p73': (0.7268, 0.8), 'T_chi0p84': (0.84, 0.8), 'T_chi0p795': (0.795, 0.8), 'T_chi0p81': (0.81, 0.8), 'T_chi0p825': (0.825, 0.8)}     # same recipe as TEMPLATES (65 Msun, q = 0.8, equal aligned spins tuned to chi_f): generic templates at the spins of the two reference sources, and three templates that sample the change of branch of the hole before absorption between 0.78 and 0.84 (used for all populations)
B = sys.argv[1]; jobs = {}
if B == 'A':
    jobs['V0'] = ['--reuse-barrier']                # default source of the pipeline: GW150914-like, source-frame 36 + 29 Msun at z = 0.09 (detector-frame masses in every step)
    jobs['GW231123'] = ['--source', '137', '103', '0.5684', '0.5053', '2200', '--redshift', '0.39', '--f-lower', '6', '--skip-stages']
    for n, (c, q) in TEMPLATES.items(): jobs[n] = tmpl(c, q)
elif B == 'M':
    for n, (c, q) in TEMPLATES_MBH.items(): jobs[n] = tmpl(c, q)
elif B == 'B':
    jobs.update({'V1': ['--drs', '0.1'], 'V2': ['--drs', '0.025'], 'V3': ['--barrier-dk', '0.0005', '--barrier-dw', '0.0025'], 'V4': ['--barrier-dk', '0.002', '--barrier-dw', '0.01'],
                 'V5': ['--td-domain', '-200', '450', '--barrier-rsmax', '2500', '--barrier-rsdec', '-8'], 'V7': ['--dw', '5e-5'], 'V8_lamthr': ['--lam-omega', '0.430885'],
                 'W_start0': ['--ramp-start', '0'], 'W_start10': ['--ramp-start', '10'], 'W_len4': ['--ramp-length', '4'], 'W_len16': ['--ramp-length', '16']})
elif B == 'I':                       # evaluations on the hole BEFORE absorption (bracket of Sec. III): progenitor (M_i, chi_i) of the finished default runs V0 and GW231123
    for n, ref, extra in (('I0', 'V0', []), ('IG', 'GW231123', ['--source', '137', '103', '0.5684', '0.5053', '2200', '--redshift', '0.39', '--f-lower', '6', '--skip-stages'])):
        b = json.load(open(f'../runs/{ref}/params_for_backreaction.json'))['pre_absorption_mapping']
        jobs[n] = extra + ['--absorbing-hole', '--remnant-mass', repr(b['M_pre_msun']), '--remnant-chi', repr(b['chi_pre'])]
if len(sys.argv) > 2: jobs = {n: a for n, a in jobs.items() if n in sys.argv[2:]}      # optional run names: python launch_batch.py I I0
procs = {}
for n, a in jobs.items():
    out = f'../runs/{n}'; os.makedirs(f'{out}/figs', exist_ok=True)
    json.dump(dict(args=BASE + a), open(f'{out}/launch_args.json', 'w'))
    procs[n] = subprocess.Popen([sys.executable, 'kerr_echo_pipeline.py'] + BASE + a + ['--out', out], stdout=open(f'{out}/pipeline.log', 'w'), stderr=subprocess.STDOUT, env=env)
codes = {n: p.wait() for n, p in procs.items()}; print(codes)
if B in ('A', 'I', 'M'):
    for n in jobs: subprocess.run([sys.executable, 'reformed_cavity.py', '--run', f'../runs/{n}'], stdout=open(f'../runs/{n}/reformed_cavity.log', 'w'), stderr=subprocess.STDOUT)
if any(codes.values()): sys.exit(1)
