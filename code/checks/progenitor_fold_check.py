"""Multiplicity of the hole before absorption across 0.78 < chi_f < 0.84.
For each generic template: all roots chi_i of the self-consistent mapping (echo_common.progenitor) and the one adopted (the root nearest to chi_f).
Scan: the same mapping for intermediate remnant spins, with the packet spectrum and ringdown energy of the nearest template (the spectrum changes slowly
with spin), to locate the interval of chi_f with three roots.   Run from code/:  python checks/progenitor_fold_check.py"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import echo_common as ec
R = '../runs'; names = ['T_chi0p73', 'T_chi0p78', 'T_chi0p795', 'T_chi0p81', 'T_chi0p825', 'T_chi0p84', 'T_chi0p90']; out = dict(templates={}, scan=[])
D = {}
for n in names:
    d = np.load(f'{R}/{n}/echo_spectra.npz'); P = json.load(open(f'{R}/{n}/params.json')); w = d['omega']; I2 = np.abs(d['incident_psi4_spectrum_rstar_m20'])**2; Ef = P['E_RD_phys_Msun']/P['Mf']
    D[n] = (w, I2, P['chif'], Ef); pg = ec.progenitor(w, I2, P['chif'], Ef, 2, 2)
    out['templates'][n] = dict(chi_f=P['chif'], roots=pg['roots'], adopted=pg['chi_i'], n_roots=pg['n_roots'], stored=P['progenitor']['chi_i'])
    print(n, 'chi_f %.4f' % P['chif'], 'roots', [round(x, 4) for x in pg['roots']], 'adopted %.4f' % pg['chi_i'], 'stored %.4f' % P['progenitor']['chi_i'])
for c in np.round(np.arange(0.780, 0.8401, 0.0025), 4):
    n = min(D, key=lambda k: abs(D[k][2] - c)); w, I2, cf, Ef = D[n]; pg = ec.progenitor(w, I2, float(c), Ef, 2, 2)
    out['scan'].append(dict(chi_f=float(c), spectrum_of=n, roots=pg['roots'], adopted=pg['chi_i'], net_frac=pg['net_frac'], amp_factor=pg['amp_factor']))
    print('scan %.4f (%s) roots %s adopted %.4f net/gross %+.3f amp %.3f' % (c, n, [round(x, 4) for x in pg['roots']], pg['chi_i'], pg['net_frac'], pg['amp_factor']))
m3 = [s['chi_f'] for s in out['scan'] if len(s['roots']) == 3]; out['three_root_interval'] = [min(m3), max(m3)] if m3 else None; print('three roots for chi_f in', out['three_root_interval'])
json.dump(out, open('checks/evidence/progenitor_fold.json', 'w'), indent=1)
