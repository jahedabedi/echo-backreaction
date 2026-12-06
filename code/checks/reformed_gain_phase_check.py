#!/usr/bin/env python
"""Why the re-formed gain of the GW231123-like source can fall below one (Sec. V).
For each reference run: cavity-mode spacing pi/|r*_wall| in units of k_c, positions of the two lobes of the survivor spectrum, and, on a fine grid of the
surface phase phi0, the flat-noise gain sqrt(int |H_surv/(1 - R_BH W)|^2 / int |H_surv|^2), the in-band resonances (minima of |1 - R_BH W|) and the
factor |1/(1 - R_BH W)| at the lobes.  Same construction as reformed_cavity.py (band grid dk = 1e-7, source at its own mass).
Writes checks/evidence/reformed_gain_phase.json (read by fill_v5.py).  Usage (from code/): python checks/reformed_gain_phase_check.py"""
import os, sys, json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
HERE = Path(__file__).resolve().parent; CODE = HERE.parent; sys.path.insert(0, str(CODE)); ROOT = Path(os.environ.get('ECHO_PROJECT', CODE.parent))
import echo_common as ec
def study(run, kc, nphi=64):
    d = np.load(ROOT/'runs'/run/'echo_spectra.npz'); prm = json.load(open(ROOT/'runs'/run/'params_for_backreaction.json'))
    wf, kf = d['omega'], d['k']; R_in, T, Atr, sq, I_in = d['R_in_SN'], d['T_SN_to_psi4inf'], d['A_trans'], d['sqrt_fin_over_fout'], d['incident_psi4_spectrum_rstar_m20']
    TH, rsw, rsp = prm['T_H_over_Minv'], prm['rstar_wall_M'], prm['rstar_ref_M']; mOm = float(wf[0] - kf[0])
    cs = lambda v: (lambda x, a=CubicSpline(wf, v.real), b=CubicSpline(wf, v.imag): a(x) + 1j*b(x))
    fT, fRs, fa, fsq = cs(T), cs(R_in*sq), cs(Atr*I_in*np.exp(1j*kf*rsp)), CubicSpline(wf, sq)
    k = np.arange(-1.35*kc, 1.35*kc, 1e-7); w = mOm + k; S = ec.window(k, kc).real; Rw = np.exp(-np.abs(k)/(2*TH)); rows = []
    for phi0 in np.linspace(0, 2*np.pi, nphi, endpoint=False):
        W = Rw*np.exp(1j*phi0)*np.exp(-2j*k*rsw); loop = fRs(w)*W; Hs = fT(w)*W*fsq(w)*fa(w)*S; f = 1/(1 - loop); a = np.abs(1 - loop)
        rows.append(dict(phi0=float(phi0), gain_flat=float(np.sqrt(np.sum(np.abs(Hs*f)**2/w**4)/np.sum(np.abs(Hs)**2/w**4))),
                         resonances_k_over_kc=[float(k[i]/kc) for i in range(1, len(k) - 1) if a[i] < a[i-1] and a[i] < a[i+1] and a[i] < 0.5],
                         factor_at_lobes=[float(np.abs(f[np.argmin(np.abs(k - x*kc))])) for x in (-0.8, 0.8)]))
    hs = np.abs(fT(w)*fsq(w)*fa(w)*S*Rw)/w**2; g = np.array([r['gain_flat'] for r in rows]); lo, hi = rows[int(np.argmin(g))], rows[int(np.argmax(g))]
    return dict(run=run, k_c=kc, mode_spacing_over_kc=float(np.pi/abs(rsw)/kc), survivor_lobes_k_over_kc=[float(k[np.argmax(np.where(k < 0, hs, 0))]/kc), float(k[np.argmax(np.where(k > 0, hs, 0))]/kc)],
                gain_flat_min=float(g.min()), gain_flat_max=float(g.max()), gain_flat_median=float(np.median(g)), share_phi0_gain_below_one=float(np.mean(g < 1)), at_min=lo, at_max=hi, n_phi0=nphi)
V = ROOT/'runs'/'V0'/'figs'; out = {}
for run, f, key in (('V0', 'dip_numbers.json', 'GW150914-like'), ('GW231123', 'dip_numbers_event2.json', 'GW231123-like')):
    o = study(run, json.load(open(V/f))['k_c']); out[key] = o
    print(f"{key}: mode spacing {o['mode_spacing_over_kc']:.3f} k_c, lobes at {o['survivor_lobes_k_over_kc'][0]:+.2f}, {o['survivor_lobes_k_over_kc'][1]:+.2f} k_c, flat gain {o['gain_flat_min']:.2f}-{o['gain_flat_max']:.2f}, "
          f"share of phi0 with gain < 1: {o['share_phi0_gain_below_one']:.3f}; at the minimum (phi0 = {o['at_min']['phi0']:.2f}): resonances at {[round(x, 2) for x in o['at_min']['resonances_k_over_kc']]} k_c, "
          f"|1/(1-loop)| at the lobes {o['at_min']['factor_at_lobes'][0]:.2f}, {o['at_min']['factor_at_lobes'][1]:.2f}")
(HERE/'evidence'/'reformed_gain_phase.json').write_text(json.dumps(out, indent=1))
