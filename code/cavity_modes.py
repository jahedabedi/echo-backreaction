#!/usr/bin/env python
"""Cavity (ergoregion) modes of the reflecting-surface cavity in the echo spectra -- the low-frequency QNMs of
Maggio, Cardoso, Dolan & Pani, PRD 99, 064007 (2019) [arXiv:1807.08840], Eqs. (29)-(30), computed here with exact Kerr barrier data.

Echo transfer function  H(w) = N(w)/D(w),  N = T W a_in (x filter S(k)),  D = 1 - R_BH W,  W = R_w e^{i phi0} e^{-2ik r*_wall} sqrt(f_in/f_out).
Modes = zeros of D.  Near each resonance (arg loop = 2 pi n)  D(w) ~ D(w_n) + D'(w_n)(w - w_n)  ->  pole w_q = w_n - D(w_n)/D'(w_n),
residue N(w_q)/D'(w_n); a mode is the damped sinusoid with spectrum N(w_n)/[D'(w_n)(w - w_q)].
Scenarios (equal-energy normalisation, eps_E = 1, IMRPhenomT GW150914-like spectrum rescaled in mass):
  A  full Boltzmann echo train, no backreaction;           B  backreaction survivor only (v5);
  C  backreaction filter on the first reflection and a re-formed surface, i.e. survivor x 1/D (in-band modes).
The spectra are re-evaluated on a fine grid (dw = 2e-6/M) so the lines (FWHM ~ 1e-4/M) are resolved.  Perfect wall: |loop| > 1 for k < 0
(ergoregion instability), the modes grow and their amplitude is set by saturation; only growth times are reported."""
import os, sys, json, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
from pycbc.waveform import get_td_waveform
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='../runs/V0'); ap.add_argument('--dw', type=float, default=2e-6)
ap.add_argument('--iso', type=float, default=0.5, help='minimum round-trip gain |loop| of a resonance counted as an isolated mode')
ap.add_argument('--phi0', type=float, nargs='*', default=[0.0, np.pi/2, np.pi, 3*np.pi/2]); A = ap.parse_args(); O = A.out; ISO = A.iso
d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq = d['sqrt_fin_over_fout']; I_in = d['incident_psi4_spectrum_rstar_m20']
S_E = d['echo_psi4_spectrum_equalE']; R_B0 = d['R_wall']
Mf, chif, rs_wall0, rs_p, TH = prm['M_f_Msun'], prm['chi_f'], prm['rstar_wall_M'], prm['rstar_ref_M'], prm['T_H_over_Minv']; mOm = float(wf[0] - kf[0])
a_in0 = Atr*I_in*np.exp(1j*kf*rs_p); W0 = R_B0*np.exp(-2j*kf*rs_wall0)*sq; j0 = np.argmin(np.abs(wf - 0.5)); scaleE = (S_E*(1 - R_in*W0)/(T*W0*a_in0))[j0].real
E_frac = P['E_RD_phys_Msun']/Mf; JE = prm['J_over_E_spectral']
def cspl(v): return (lambda x, a=CubicSpline(wf, v.real), b=CubicSpline(wf, v.imag): a(x) + 1j*b(x))
fT, fRs, fa, fsq = cspl(T), cspl(R_in*sq), cspl(a_in0), CubicSpline(wf, sq)                       # smooth functions (T has a simple zero at k=0: spline Re/Im)
w = np.arange(0.2505, 0.7495, A.dw); k = w - mOm
taper = np.ones_like(w); e1 = w < 0.28; e2 = w > 0.70
taper[e1] = 0.5 - 0.5*np.cos(np.pi*(w[e1] - 0.25)/0.03); taper[e2] = 0.5 + 0.5*np.cos(np.pi*(w[e2] - 0.70)/0.05)
Tw, Rsw, aw, sqw = fT(w), fRs(w), fa(w), fsq(w)
PS = ec.all_psds(HERE)
SRC = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); ZS = P.get('redshift', 0.0); FLOW = P.get('f_lower', 20.0)      # strain scale from the run's own source: detector-frame masses (1+z) m, at the reference distance 410 Mpc
hp, hc = get_td_waveform(approximant='IMRPhenomT', mass1=SRC[0]*(1 + ZS), mass2=SRC[1]*(1 + ZS), spin1z=SRC[2], spin2z=SRC[3], distance=410.0, inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=FLOW)
sc = float(np.abs(hp.numpy() - 1j*hc.numpy()).max())
def snr(H, ww, M, D, det): return ec.snr(H*(-2/ww**2), ww, M, D, *PS[det], 0.5 if det in ec.SPACE else 0.25, sc, Mf)
CASES = [('aLIGO O4', 67.0, 410.0), ('CE', 300.0, 410.0), ('ET-D', 1200.0, 410.0), ('LISA', 3e6, 3000.0), ('DECIGO', 1e5, 3000.0)]
def build(Mw, wall, phi0):
    rsw = ec.wall_rstar(Mw, chif); Rw = np.exp(-np.abs(k)/(2*TH)) if wall == 'Boltzmann' else np.ones_like(w)
    W = Rw*np.exp(1j*phi0)*np.exp(-2j*k*rsw); loop = Rsw*W; N = Tw*W*sqw*aw*scaleE*taper     # W of the paper = Rw e^{i phi0} e^{-2ik r*} sqrt(f_in/f_out)
    br = ec.backreaction_net(prm, Mw, chif, E_frac, JE, 1.0); S = ec.window(k, br['kc'])
    return dict(loop=loop, N=N, S=S, kc=br['kc'], rsw=rsw)
def modes(B, filt):
    """poles of 1/D: resonances where arg(loop) = 2 pi n (phase crosses 0 mod 2 pi)"""
    lp = B['loop']; ph = np.angle(lp); i = np.where((ph[:-1] < 0) & (ph[1:] >= 0) & (np.abs(lp[:-1]) > ISO))[0]
    out = []
    for j in i:
        Dn = 1 - lp[j]; dD = -(lp[j+1] - lp[j-1])/(w[j+1] - w[j-1]); wq = w[j] - Dn/dD
        Nn = (B['N']*(B['S'] if filt else 1.0))[j]
        out.append(dict(j=int(j), wR=float(wq.real), wI=float(wq.imag), k_over_kc=float((wq.real - mOm)/B['kc']), res=Nn/dD, gain=float(abs(lp[j]))))
    return out
def mode_snr(m, M, D, det):
    g = max(abs(m['wI']), 2*A.dw); ww = m['wR'] + g*np.linspace(-400, 400, 40001)          # Lorentzian on a local grid, +-400 half-widths
    H = m['res']/(ww - (m['wR'] + 1j*m['wI'])); return snr(H, ww, M, D, det)
res = dict(meta=dict(dw=A.dw, phi0=list(A.phi0), cases=CASES, m_Omega_H=mOm, T_H=TH), rows=[])
# coarse-grid check of scenario A against the pipeline's own spectrum S_E (phi0 = 0, M = M_f)
chk = {c[0]: (snr(S_E, wf, Mf, c[2], c[0]), None) for c in CASES[:1]}
for phi0 in A.phi0:
    for det, M, D in CASES:
        B = build(M, 'Boltzmann', phi0)
        HA = B['N']/(1 - B['loop']); HB = B['N']*B['S']; HC = HB/(1 - B['loop'])
        sA, sB, sC = snr(HA, w, M, D, det), snr(HB, w, M, D, det), snr(HC, w, M, D, det)
        mA = modes(B, False); mC = [m for m in modes(B, True) if abs(m['k_over_kc']) < 1.3]
        for m in mA: m['snr'] = mode_snr(m, M, D, det)
        for m in mC: m['snr'] = mode_snr(m, M, D, det)
        near = [m for m in mA if abs(m['k_over_kc']) < 1.3]
        bestA = max(mA, key=lambda m: m['snr']); bestC = max(mC, key=lambda m: m['snr']) if mC else None
        row = dict(phi0=phi0, det=det, M=M, D_Mpc=D, kc=B['kc'], snr_train_A=sA, snr_survivor_B=sB, snr_reformed_C=sC,
                   modesA_sum_snr2_frac=float(sum(m['snr']**2 for m in mA)/sA**2), nearA_sum_snr2_frac=float(sum(m['snr']**2 for m in near)/sA**2),
                   bestA=dict(k_over_kc=bestA['k_over_kc'], MwR=bestA['wR'], MwI=bestA['wI'], snr=bestA['snr']),
                   nearA=[dict(k_over_kc=m['k_over_kc'], MwI=m['wI'], snr=m['snr']) for m in near],
                   modesC=[dict(k_over_kc=m['k_over_kc'], MwR=m['wR'], MwI=m['wI'], Q=m['wR']/(2*abs(m['wI'])), snr=m['snr']) for m in mC],
                   C_sum_snr2_frac=float(sum(m['snr']**2 for m in mC)/sC**2) if mC else 0.0, n_modes_A=len(mA))
        res['rows'].append(row)
        print(f"phi0={phi0:4.2f} {det:8s} M={M:<8g}: A train {sA:8.3g} | modes {len(mA)}: sum rho^2/rho_A^2 = {row['modesA_sum_snr2_frac']:.2f}, |k|<1.3kc: {row['nearA_sum_snr2_frac']:.2e}, "
              f"best mode {bestA['snr']:.3g} at k={bestA['k_over_kc']:+.1f}kc | B survivor {sB:.3g} | C re-formed {sC:.3g} (x{sC/sB:.2f}); in-band modes: "
              + ', '.join(f"k={m['k_over_kc']:+.2f}kc Q={m['wR']/(2*abs(m['wI'])):.0f} rho={m['snr']:.3g}" for m in mC))
    # perfect wall: growth times of the in-band modes (M = M_f)
    Bp = build(Mf, 'perfect', phi0); mp = [m for m in modes(Bp, False) if abs(m['k_over_kc']) < 1.3]
    res.setdefault('perfect', []).append(dict(phi0=phi0, modes=[dict(k_over_kc=m['k_over_kc'], MwI=m['wI'], efold_M=(1/m['wI'] if m['wI'] > 0 else None)) for m in mp]))
    print(f"phi0={phi0:4.2f} perfect wall, in-band modes: " + ', '.join(f"k={m['k_over_kc']:+.2f}kc Mw_I={m['wI']:+.2e}" for m in mp))
res['check_coarse_pipeline_trainA_O4'] = chk['aLIGO O4'][0]
json.dump(res, open(f'{O}/cavity_modes.json', 'w'), indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
print('coarse-grid pipeline train SNR (O4, 67 Msun, phi0=0):', chk['aLIGO O4'][0])
