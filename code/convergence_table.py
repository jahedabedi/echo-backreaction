#!/usr/bin/env python
"""
convergence_table.py -- convergence / boundary / background-bracket table of the survivor observables (Boltzmann surface; convergence table of the paper).
Reads, for each run directory  runs/<V>/ :  figs/dip_numbers.json (backreaction_dip_figures.py), backreaction/backreaction_detectability.csv
(stage 7), params_for_backreaction.json.  Relative changes are with respect to V0.
Usage (from code/):  python convergence_table.py --runs ../runs --out ../runs/convergence_table.txt
"""
import os, json, csv, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--runs', default='../runs'); ap.add_argument('--out', default='../runs/convergence_table.txt'); A = ap.parse_args()
LABELS = {'V0': 'nominal (dr*=0.05M, r* in [-150,350]M, barrier dw=0.005, dk=0.001, dw_f=1e-4)', 'V1': 'TD grid dr*=0.1M', 'V2': 'TD grid dr*=0.025M',
          'V3': 'barrier grid dw=0.0025, dk=5e-4', 'V4': 'barrier grid dw=0.01, dk=2e-3', 'V5': 'boundaries: r* in [-200,450]M, up-solution from 2500M, decomposition at -8M',
          'V7': 'spectral step dw_f=5e-5'}
CASES = [('aLIGO O4', '67'), ('CE', '67'), ('CE', '300'), ('ET-D', '1200'), ('LISA', '3000000')]
def load(V):
    d = os.path.join(A.runs, V); dn = json.load(open(f'{d}/figs/dip_numbers.json')); pr = json.load(open(f'{d}/params_for_backreaction.json'))
    rows = list(csv.DictReader(open(f'{d}/backreaction/backreaction_detectability.csv')))
    def snr(det, M):
        for r in rows:
            if r['detector'] == det and abs(float(r['M_msun']) - float(M)) < 1e-6*float(M): return float(r['snr_survivor_BR'])
        return float('nan')
    out = dict(Lstar=dn['L_star'], kc=dn['k_c'], peakB=dn['survivor']['Boltzmann']['peak'], dipB=dn['survivor']['Boltzmann']['dip_depth'],
               sepB=dn['survivor']['Boltzmann']['hump_sep_M'], nodeB=dn['survivor']['Boltzmann']['node_time_minus_echo_M'], JE=pr.get('J_over_E_spectral', float('nan')),
               net_over_gross=pr.get('E_net_over_gross', float('nan')))
    for det, M in CASES: out[f'snrB {det} {M}'] = snr(det, M)
    return out
res = {V: load(V) for V in LABELS if os.path.exists(os.path.join(A.runs, V, 'figs', 'dip_numbers.json')) and os.path.exists(os.path.join(A.runs, V, 'backreaction', 'backreaction_detectability.csv'))}
ref = res['V0']; L = []
L.append(f"{'run':4s} {'L*[M]':>8s} {'peak_B':>10s} {'dpeak':>7s} {'SNR_B O4':>9s} {'dSNR':>7s} {'CE62':>7s} {'CE300':>7s} {'ET1200':>7s} {'LISA3e6':>8s} {'dip B':>6s} {'sep B':>6s} {'node':>5s}  description")
for V, r in res.items():
    dpk = r['peakB']/ref['peakB'] - 1; dsn = r['snrB aLIGO O4 67']/ref['snrB aLIGO O4 67'] - 1
    L.append(f"{V:4s} {r['Lstar']:8.2f} {r['peakB']:10.4e} {dpk:+7.2%} {r['snrB aLIGO O4 67']:9.4f} {dsn:+7.2%} {r['snrB CE 67']:7.3f} {r['snrB CE 300']:7.3f} "
             f"{r['snrB ET-D 1200']:7.3f} {r['snrB LISA 3000000']:8.3f} {r['dipB']:6.3f} {r['sepB']:6.0f} {r['nodeB']:+5.0f}  {LABELS[V]}")
num = [V for V in res if V != 'V0']
if num:
    span = lambda key: max(abs(res[V][key]/ref[key] - 1) for V in num)
    L.append(f"numerical spread ({','.join(num)} vs V0): survivor peak {span('peakB'):.2%}, O4 SNR {span('snrB aLIGO O4 67'):.2%}, CE300 SNR {span('snrB CE 300'):.2%}, LISA SNR {span('snrB LISA 3000000'):.2%}, "
             f"dip depth {max(abs(res[V]['dipB'] - ref['dipB']) for V in num):.4f} (abs), hump separation {max(abs(res[V]['sepB'] - ref['sepB']) for V in num):.0f} M, node {max(abs(res[V]['nodeB'] - ref['nodeB']) for V in num):.0f} M")
open(A.out, 'w').write('\n'.join(L) + '\n'); json.dump(res, open(A.out.replace('.txt', '.json'), 'w'), indent=1); print('\n'.join(L))
