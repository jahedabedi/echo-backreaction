#!/usr/bin/env python
"""Why the subdominant modes contribute so little: per mode, the ingoing energy, the spectral density of the ingoing packet at the threshold m Omega_H,
and the greybody factor at the edge of the escape band, relative to (2,2).  Writes <modes>/modes_factors.json."""
import json, sys, numpy as np, qnm
from scipy.interpolate import CubicSpline
D = sys.argv[1] if len(sys.argv) > 1 else '../runs/modes/NRHybSur3dq8'
R = json.load(open(f'{D}/modes_survivor.json')); pb0 = json.load(open('../runs/V0/params_for_backreaction.json')); OmH = pb0['Omega_H']; chif = pb0['chi_f']; kc = pb0['pre_absorption_mapping']['kc_pre_units']*pb0['pre_absorption_mapping']['ratio']   # k_c of the reference run [1/M_f]
out = {}
for lm, e in R['modes'].items():
    l, m = e['l'], e['m']; d = np.load(f'{D}/L{l}M{m}/echo_spectra.npz'); p = json.load(open(f'{D}/L{l}M{m}/params.json')); pb = json.load(open(f'{D}/L{l}M{m}/params_for_backreaction.json'))
    w = d['omega']; I = np.abs(d['incident_psi4_spectrum_rstar_m20'])*pb['scaleE']; G = d['Gamma']
    wth = max(m*OmH, 1.0*kc); wq = qnm.modes_cache(s=-2, l=l, m=m, n=0)(a=chif)[0]; wR = wq.real
    out[lm] = dict(l=l, m=m, wR=wR, wI=abs(wq.imag), tunnel=(wR - m*OmH)/abs(wq.imag), thr_over_wR=m*OmH/wR, E_RD_Msun=p['E_RD_phys_Msun']*(0.5 if m == 0 else 1.0),   # params.json counts a +-m pair (factor 2); m = 0 is a single mode
                   I_thr=float(CubicSpline(w, I)(wth)), I_peak=float(I.max()),
                   Gamma_edge=float(CubicSpline(w, G)(max(m*OmH + 1.3*kc, w[0]))), E_echo_rel22=e['energy_rel_22']['ref_B_median'])
o22 = out['2,2']
print(f"{'mode':7s}{'(wR-mOm)/wI':>12s}{'mOmH/wR':>8s}{'E_RD/E22':>10s}{'I(thr)/I(pk)':>13s}{'I(thr)^2/22':>12s}{'Gam(edge)':>11s}{'Gam/22':>10s}{'E_echo/22':>11s}")
for lm, o in sorted(out.items(), key=lambda t: -t[1]['E_echo_rel22']):
    o['E_RD_rel22'] = o['E_RD_Msun']/o22['E_RD_Msun']; o['I2_thr_rel22'] = (o['I_thr']/o22['I_thr'])**2; o['Gamma_edge_rel22'] = o['Gamma_edge']/o22['Gamma_edge']
    print(f"({lm})  {o['tunnel']:12.2f}{o['thr_over_wR']:8.3f}{o['E_RD_rel22']:10.2e}{o['I_thr']/o['I_peak']:13.2e}{o['I2_thr_rel22']:12.2e}{o['Gamma_edge']:11.2e}{o['Gamma_edge_rel22']:10.2e}{o['E_echo_rel22']:11.2e}")
for lm in ('2,0', '3,0'):
    rows = R['modes'][lm]['rows']; b = max(rows, key=lambda x: x['ref_B'][1]); r22 = [x for x in R['modes']['2,2']['rows'] if x['det'] == b['det'] and x['M'] == b['M']][0]
    out[lm]['max_snr'] = dict(det=b['det'], M=b['M'], ref_B=b['ref_B'][1], ref_B_22=r22['ref_B'][1])
    print(f"({lm}) largest re-formed Boltzmann SNR (fo-equivalent) over all detectors/masses: {b['ref_B'][1]:.2e} ({b['det']}, {b['M']:g} Msun); (2,2) there {r22['ref_B'][1]:.3g}")
# worst case over inclination: share of SNR^2 not in (2,2) at inclination iota (incoherent +-m groups; m = 0 counted once), all detectors/masses
import lal
def Y2(l, m, i): return abs(lal.SpinWeightedSphericalHarmonic(i, 0.0, -2, l, m))**2
worst = (0.0, None, None)
for k_, tot in R['totals'].items():
    det, M = k_.split('|'); M = float(M); rows = {lm: [x for x in e['rows'] if x['det'] == det and x['M'] == M][0] for lm, e in R['modes'].items()}
    for inc in np.linspace(0, np.pi/2, 19):
        p_ = {lm: (Y2(r_['l'] if False else int(lm.split(',')[0]), int(lm.split(',')[1]), inc) + (Y2(int(lm.split(',')[0]), -int(lm.split(',')[1]), inc) if lm.split(',')[1] != '0' else 0.0))*rows[lm]['ref_B'][1]**2 for lm, r_ in R['modes'].items()}
        S = sum(p_.values())
        if p_['2,2'] > 0 and 1 - p_['2,2']/S > worst[0]: worst = (1 - p_['2,2']/S, k_, float(np.degrees(inc)))
out['_inclination_worst'] = dict(share=worst[0], case=worst[1], iota_deg=worst[2]); print(f"worst inclination share of non-(2,2) SNR^2: {worst[0]:.2e} ({worst[1]}, iota = {worst[2]:.0f} deg)")
json.dump(out, open(f'{D}/modes_factors.json', 'w'), indent=1)
