#!/usr/bin/env python
"""Multi-mode echo study: survivor (single reflection) and re-formed-surface signals for every (l, m) mode of the source.
Input: single-mode pipeline runs  <modes>/L{l}M{m}/{echo_spectra.npz, params_for_backreaction.json}  (kerr_echo_pipeline.py --mode-file ... --ell l --emm m),
       made from NRHybSur3dq8 modes (make_modes.py); reference run ../runs/V0 (IMRPhenomT, l=m=2) for the backreaction geometry and the detector set-up.
Model: for every mode the escape filter is centred on that mode's superradiant threshold, k = w - m Omega_H, with the common width k_c(M) = pi/L_*(M)
       of the reference run (the subdominant modes add ~1% to the absorbed energy); Boltzmann |R_wall| = exp(-|k|/2T_H); constant wall phase phi0.
       m = 0: threshold at w = 0, band 0 < w < 1.35 k_c (the w < 0 half is the mirror image and is included in the SNR convention below).
SNR conventions: 'fo-equivalent' rho_lm = SNR of the mode as if it had the (2,2) face-on angular factor (same formula as the paper's face-on SNRs).
       Averaged over orientation (and, for ground detectors, sky position and polarisation) each mode group (l,|m|) contributes rho_avg^2 = c rho_lm^2,
       c = 0.16 (ground) or 0.4 (space; inclination only), and the groups add in quadrature (orthonormal harmonics; m = 0 counted once, +-m pairs once).
       Face-on (iota = 0) only m = 2 radiates: coherent sum of (2,2), (3,2), (4,2) with -2Y_l2(0) = sqrt((2l+1)/4pi).
Writes <modes>/modes_survivor.json.  Usage (from code/): python modes_survivor.py --modes ../runs/modes/NRHybSur3dq8 --ref ../runs/V0"""
import os, sys, json, glob, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
ap = argparse.ArgumentParser(); ap.add_argument('--modes', default='../runs/modes/NRHybSur3dq8'); ap.add_argument('--ref', default='../runs/V0')
ap.add_argument('--nphi', type=int, default=16); ap.add_argument('--dw', type=float, default=1e-7); A = ap.parse_args()
prm0 = json.load(open(f'{A.ref}/params_for_backreaction.json')); P0 = json.load(open(f'{A.ref}/params.json'))
Mf, chif, TH = prm0['M_f_Msun'], prm0['chi_f'], prm0['T_H_over_Minv']; E_frac = P0['E_RD_phys_Msun']/Mf; JE = prm0['J_over_E_spectral']
OmH = prm0['Omega_H']; PS = ec.all_psds(HERE); sc = ec.source_peak_strain(P0)                  # face-on |h22| peak of the reference source at 410 Mpc, detector-frame masses (all three models agree)
def snr(H, w, M, D, det): return ec.snr(H*(-2/w**2), w, M, D, *PS[det], 0.5 if det in ec.SPACE else 0.25, sc, Mf)
PHI = np.linspace(0, 2*np.pi, A.nphi, endpoint=False)
DETS = {'aLIGO O4': [67.0, 300.0], 'aLIGO design': [67.0, 300.0], 'A+': [67.0, 300.0], 'Adv. Virgo': [67.0, 300.0], 'KAGRA': [67.0, 300.0],
        'ET-D': [30.0, 67.0, 130.0, 300.0, 500.0, 800.0, 1200.0, 2000.0], 'CE': [30.0, 67.0, 130.0, 300.0, 500.0, 800.0, 1200.0, 2000.0],
        'LISA': [1e5, 3e5, 1e6, 3e6, 1e7, 3e7], 'Taiji': [1e5, 3e5, 1e6, 3e6, 1e7, 3e7], 'TianQin': [1e5, 3e5, 1e6, 3e6, 1e7], 'DECIGO': [1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]}
DIST = {d: (3000.0 if d in ec.SPACE else 410.0) for d in DETS}
class Mode:
    def __init__(self, run):
        d = np.load(f'{run}/echo_spectra.npz'); p = json.load(open(f'{run}/params_for_backreaction.json'))
        self.l, self.m = p['ell'], p['emm']; self.scaleE = p['scaleE']; wf = d['omega']; kf = d['k']; self.wlo = float(wf[0])
        a_in0 = d['A_trans']*d['incident_psi4_spectrum_rstar_m20']*np.exp(1j*kf*p['rstar_ref_M'])
        cs = lambda v: (lambda x, a=CubicSpline(wf, v.real), b=CubicSpline(wf, v.imag): a(x) + 1j*b(x))
        self.fT, self.fRs, self.fa, self.fsq = cs(d['T_SN_to_psi4inf']), cs(d['R_in_SN']*d['sqrt_fin_over_fout']), cs(a_in0), CubicSpline(wf, d['sqrt_fin_over_fout'])
        self.Gam = CubicSpline(wf, d['Gamma']); self.p = p
    def band(self, M):
        br = ec.backreaction_net(prm0, M, chif, E_frac, JE, 1.0); kc = br['kc']; k = np.arange(-1.35*kc, 1.35*kc, A.dw); w = self.m*OmH + k
        if self.m == 0: ok = w >= self.wlo; k, w = k[ok], w[ok]                       # positive-frequency half (w < 0: mirror image)
        return dict(k=k, w=w, kc=kc, rsw=ec.wall_rstar(M, chif), S=ec.window(k, kc), T=self.fT(w), Rs=self.fRs(w), a=self.fa(w), sq=self.fsq(w))
    def spectra(self, Bd, wall, phi0, mode, N=100):
        k = Bd['k']; Rw = np.exp(-np.abs(k)/(2*TH)) if wall == 'B' else np.ones_like(k)
        W = Rw*np.exp(1j*phi0)*np.exp(-2j*k*Bd['rsw']); loop = Bd['Rs']*W; H = Bd['T']*W*Bd['sq']*Bd['a']*self.scaleE*Bd['S']
        if mode == 'reformed': H = H*(1/(1 - loop) if wall == 'B' else (1 - loop**N)/(1 - loop))
        return H
runs = sorted(glob.glob(f'{A.modes}/L*M*/params_for_backreaction.json')); MODES = {}
for r in runs:
    md = Mode(os.path.dirname(r)); MODES[(md.l, md.m)] = md
print('modes:', sorted(MODES))
res = dict(model=A.modes, ref=A.ref, phi0=PHI.tolist(), modes={}, conventions=dict(c_ground=0.16, c_space=0.4))
for (l, m), md in sorted(MODES.items()):
    Bd = md.band(Mf); w = Bd['w']; dwb = A.dw
    def Erad(H): return float(np.sum(np.abs(H)**2/w**2)*dwb/(2*np.pi)/(4*np.pi)*(2.0 if m == 0 else 1.0))   # energy at infinity (psi4 units; m=0: both signs of w)
    Ener = dict(surv_B=Erad(md.spectra(Bd, 'B', 0.0, 'single')), surv_P=Erad(md.spectra(Bd, 'P', 0.0, 'single')),
                ref_B=[Erad(md.spectra(Bd, 'B', ph, 'reformed')) for ph in PHI], ref_P100=[Erad(md.spectra(Bd, 'P', ph, 'reformed')) for ph in PHI])
    e = dict(l=l, m=m, threshold_Mw=m*OmH, energy_Mf=Ener, f_band_edge_Hz_at_Mf=float((m*OmH + 1.3*Bd['kc'])/(2*np.pi*Mf*4.925491025543576e-06)), Gamma_at_band_edge=float(md.Gam(max(m*OmH + 1.3*Bd['kc'], md.wlo + 1e-6))), scaleE=md.scaleE, rows=[])
    for det, Ms in DETS.items():
        for M in Ms:
            Bd = md.band(M); w = Bd['w']
            sB, sP = snr(md.spectra(Bd, 'B', 0.0, 'single'), w, M, DIST[det], det), snr(md.spectra(Bd, 'P', 0.0, 'single'), w, M, DIST[det], det)
            rB = [snr(md.spectra(Bd, 'B', ph, 'reformed'), w, M, DIST[det], det) for ph in PHI]
            rP = [snr(md.spectra(Bd, 'P', ph, 'reformed'), w, M, DIST[det], det) for ph in PHI]
            e['rows'].append(dict(det=det, M=M, D_Mpc=DIST[det], surv_B=sB, surv_P=sP, ref_B=[min(rB), float(np.median(rB)), max(rB)], ref_P100=[min(rP), float(np.median(rP)), max(rP)],
                                  ref_B_phi=rB, ref_P_phi=rP))
    res['modes'][f'{l},{m}'] = e
    r62 = [x for x in e['rows'] if x['det'] == 'CE' and x['M'] == 300.0][0]
    print(f"({l},{m}): threshold Mw = {m*OmH:.4f}; CE 300 Msun fo-equiv SNR: survivor B {r62['surv_B']:.3g} P {r62['surv_P']:.3g}; re-formed B {r62['ref_B'][1]:.3g} (median), P100 {r62['ref_P100'][1]:.3g}")
# totals, shares, face-on coherent m = 2 sum
tot = {}
for det, Ms in DETS.items():
    c = 0.4 if det in ec.SPACE else 0.16
    for M in Ms:
        rows = {lm: [x for x in e['rows'] if x['det'] == det and x['M'] == M][0] for lm, e in res['modes'].items()}
        out = {}
        for key, f in (('surv_B', lambda x: x['surv_B']), ('surv_P', lambda x: x['surv_P']), ('ref_B', lambda x: x['ref_B'][1]), ('ref_P100', lambda x: x['ref_P100'][1])):
            s2 = {lm: f(x)**2 for lm, x in rows.items()}; S = sum(s2.values())
            out[key] = dict(avg_total=float(np.sqrt(c*S)), avg_22=float(np.sqrt(c*s2.get('2,2', 0.0))), share={lm: (v/S if S > 0 else 0.0) for lm, v in s2.items()})
        # face-on: coherent sum of the m = 2 modes on the common band (same phi0 for all modes)
        m2 = [(l, MODES[(l, 2)]) for l in (2, 3, 4) if (l, 2) in MODES]
        if (2, 2) not in MODES: tot[f'{det}|{M:g}'] = out; continue
        Bds = {l: md.band(M) for l, md in m2}; w = Bds[2]['w']
        for key, wall, mode in (('surv_B', 'B', 'single'), ('ref_B', 'B', 'reformed')):
            vals = []
            for ph in (PHI if mode == 'reformed' else [0.0]):
                H = sum(np.sqrt((2*l + 1)/5)*md.spectra(Bds[l], wall, ph, mode) for l, md in m2); vals.append(snr(H, w, M, DIST[det], det))
            out[key]['faceon_m2_coherent'] = float(np.median(vals)); out[key]['faceon_22_only'] = rows['2,2'][key][1] if key == 'ref_B' else rows['2,2']['surv_B']
        tot[f'{det}|{M:g}'] = out
res['totals'] = tot
if '2,2' in res['modes']:                                   # energies relative to (2,2): detector-independent comparison of the modes
    E22 = res['modes']['2,2']['energy_Mf']
    for lm, e in res['modes'].items():
        E = e['energy_Mf']; e['energy_rel_22'] = dict(surv_B=E['surv_B']/E22['surv_B'], surv_P=E['surv_P']/E22['surv_P'],
                                                      ref_B_median=float(np.median(E['ref_B'])/np.median(E22['ref_B'])), ref_P100_median=float(np.median(E['ref_P100'])/np.median(E22['ref_P100'])))
        print(f"({lm}): band edge {e['f_band_edge_Hz_at_Mf']:.1f} Hz at {Mf:.1f} Msun; energy / (2,2): survivor B {e['energy_rel_22']['surv_B']:.3e}, re-formed B {e['energy_rel_22']['ref_B_median']:.3e}, re-formed P100 {e['energy_rel_22']['ref_P100_median']:.3e}")
for k_ in ('CE|300', 'ET-D|1200', 'LISA|3e+06', 'DECIGO|100000'):
    o = tot[k_]
    if 'faceon_m2_coherent' not in o['ref_B']: continue
    sh = o['ref_B']['share']; top = sorted(sh.items(), key=lambda t: -t[1])[:5]
    print(f"{k_:14s} re-formed B: orientation-avg total {o['ref_B']['avg_total']:.3g} vs (2,2) alone {o['ref_B']['avg_22']:.3g}; shares " + ', '.join(f"({a}) {100*b:.3g}%" for a, b in top)
          + f"; face-on m=2 coherent {o['ref_B']['faceon_m2_coherent']:.3g} vs (2,2) {o['ref_B']['faceon_22_only']:.3g}")
json.dump(res, open(f'{A.modes}/modes_survivor.json', 'w'), indent=1); print('->', f'{A.modes}/modes_survivor.json')
