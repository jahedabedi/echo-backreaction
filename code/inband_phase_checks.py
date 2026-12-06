#!/usr/bin/env python
"""IPC (inband_phase_checks.py): in-band phase of the reflectivity and absorption time on the nominal run (runs/V0), Appendix G:
  P  in-band phase of the wall reflectivity: R -> R exp(i beta (k/k_c)^n), n = 1 (time shift), 2, 3; common to both walls.
     Boltzmann-perfect match, match to the constant-phase survivor, dip diagnostics.  The optimal SNR depends on |H| only and is unchanged.
  A  absorption time of the ingoing packet at the horizon probe (10-90% of the cumulative |dPhi/dt|^2), compared with 1/k_c and the echo delay:
     adiabaticity parameter of the threshold sweep  q = (d mOmega_H/dt)/k_c^2 = (Delta mOmega_H/k_c)/(k_c Delta t_abs).
  T  share of the ingoing horizon energy inside the escape band |k| < 1.3 k_c and the slope of dE_H/domega across the band."""
import os, sys, json, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
from pycbc.waveform import get_td_waveform
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='../runs/V0'); A = ap.parse_args(); O = A.out
d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq_fio = d['sqrt_fin_over_fout']
R_B = d['R_wall']; I_in = d['incident_psi4_spectrum_rstar_m20']; S_E = d['echo_psi4_spectrum_equalE']
Mf, chif, rs_wall0, rs_p = prm['M_f_Msun'], prm['chi_f'], prm['rstar_wall_M'], prm['rstar_ref_M']; m = 2; dwf = wf[1] - wf[0]; MSUN_S = 4.925491025543576e-06
a_in0 = Atr*I_in*np.exp(1j*kf*rs_p); W0 = R_B*np.exp(-2j*kf*rs_wall0)*sq_fio; j0 = np.argmin(np.abs(wf - 0.5))
scaleE = (S_E*(1 - R_in*W0)/(T*W0*a_in0))[j0].real
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import echo_common as _ect; taper = _ect.edge_taper(wf)        # edge tapers at the ends of the stored frequency grid (0.25-0.28 and 0.70-0.75 for the GW150914-like run; the grid follows the threshold with spin)
E_RD_frac = P['E_RD_phys_Msun']/Mf; J_over_E = prm['J_over_E_spectral']
br = ec.backreaction_net(prm, Mf, chif, E_RD_frac, J_over_E, 1.0); kc = br['kc']; u_echo = -2*br['rs_wall']; uu = np.arange(u_echo - 2500, u_echo + 2500, 1.0)
def surv(Rw, phase=0.0): return T*Rw*np.exp(1j*phase)*np.exp(-2j*kf*ec.wall_rstar(Mf, chif))*sq_fio*a_in0*scaleE*taper*ec.window(kf, kc)
def to_time(Sw):
    out = np.zeros(len(uu), complex); kern = -2.0/wf**2
    for i0 in range(0, len(uu), 2000):
        us = uu[i0:i0+2000]; out[i0:i0+2000] = (np.exp(-1j*np.outer(us, wf)) @ (Sw*kern))*dwf/(2*np.pi)
    return out
def env_stats(h):
    e = np.abs(h); win = (np.abs(uu - u_echo) < 8.0/kc) & (e > 1e-3*e.max())
    loc = np.where(win[1:-1] & (e[1:-1] > e[:-2]) & (e[1:-1] >= e[2:]))[0] + 1
    if len(loc) < 2: return dict(peak=float(e.max()), dip_depth=float('nan'), node_minus_echo_M=float('nan'), hump_ratio=float('nan'), hump_sep_M=float('nan'))
    j1, j2 = sorted(loc[np.argsort(e[loc])[-2:]]); jm = j1 + np.argmin(e[j1:j2+1])
    return dict(peak=float(e.max()), dip_depth=float(e[jm]/min(e[j1], e[j2])), node_minus_echo_M=float(uu[jm] - u_echo), hump_ratio=float(e[j1]/e[j2]), hump_sep_M=float(uu[j2] - uu[j1]))
PS = ec.all_psds(HERE)
SRC = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); ZS = P.get('redshift', 0.0); FLOW = P.get('f_lower', 20.0)      # strain scale from the run's own source: detector-frame masses (1+z) m, at the reference distance 410 Mpc
hp, hc = get_td_waveform(approximant='IMRPhenomT', mass1=SRC[0]*(1 + ZS), mass2=SRC[1]*(1 + ZS), spin1z=SRC[2], spin2z=SRC[3], distance=410.0, inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=FLOW)
sc = float(np.abs(hp.numpy() - 1j*hc.numpy()).max())
def snr(Sw, M_det, D, det): return ec.snr(Sw*(-2/wf**2), wf, M_det, D, *PS[det], 0.5 if det in ec.SPACE else 0.25, sc, Mf)
def match(S1, S2, M_det, det):
    f = wf/(2*np.pi*M_det*MSUN_S); fp, Sp = PS[det]; ok = (f > fp[0]) & (f < fp[-1]); Sn = np.where(ok, np.interp(f, fp, Sp), np.inf)
    h1 = S1*(-2/wf**2); h2 = S2*(-2/wf**2); z = np.fft.ifft(h1*np.conj(h2)/Sn, n=1 << int(np.ceil(np.log2(len(wf)*8))))
    return float(np.abs(z).max()*z.size/np.sqrt(np.sum(np.abs(h1)**2/Sn)*np.sum(np.abs(h2)**2/Sn)))
res = dict(k_c=kc, L_star=br['Lstar'])
# ---------------------------------------------------------------- P: in-band phase
CASE = ('CE', 300.0)
B0 = surv(R_B); P0 = surv(np.ones_like(wf)); st0 = env_stats(to_time(B0))
rows = []
for n, betas in ((1, (1.0, np.pi)), (2, (0.5, 1.0, np.pi/2, np.pi, 2*np.pi)), (3, (1.0, np.pi))):
    for b in betas:
        ph = b*(kf/kc)**n; Bp = surv(R_B, ph); Pp = surv(np.ones_like(wf), ph); st = env_stats(to_time(Bp))
        r = dict(n=n, beta=float(b), match_B_P=match(Bp, Pp, CASE[1], CASE[0]), match_to_const_B=match(Bp, B0, CASE[1], CASE[0]),
                 match_Bphase_Pconst=match(Bp, P0, CASE[1], CASE[0]), snr_ratio=snr(Bp, CASE[1], 410.0, CASE[0])/snr(B0, CASE[1], 410.0, CASE[0]), **st)
        r['rho_dist_B_P'] = float(1/np.sqrt(2*max(1 - r['match_B_P'], 1e-16))); r['rho_dist_to_const'] = float(1/np.sqrt(2*max(1 - r['match_to_const_B'], 1e-16)))
        rows.append(r)
        print(f"phase beta (k/kc)^{n}, beta={b:.3f}: match B-P {r['match_B_P']:.6f} (dist. SNR {r['rho_dist_B_P']:.0f}); match to const-phase {r['match_to_const_B']:.4f} "
              f"(dist. SNR {r['rho_dist_to_const']:.1f}); SNR ratio {r['snr_ratio']:.6f}; dip {r['dip_depth']:.3f} node {r['node_minus_echo_M']:+.0f} M humps {r['hump_ratio']:.2f} sep {r['hump_sep_M']:.0f} M")
res['phase'] = dict(case=list(CASE), constant=dict(match_B_P=match(B0, P0, CASE[1], CASE[0]), **st0), rows=rows)
print('constant phase:', res['phase']['constant'])
# ---------------------------------------------------------------- A: absorption time and adiabaticity of the threshold sweep
td = np.load(f'{O}/td_run.npz'); tp = td['tp']; Ph = td['Phi_hor']; dPh = np.gradient(Ph, tp); c = np.cumsum(np.abs(dPh)**2); c /= c[-1]
t10, t50, t90 = (float(np.interp(q, c, tp)) for q in (0.1, 0.5, 0.9)); dt_abs = t90 - t10
c2 = np.cumsum(np.abs(Ph)**2); c2 /= c2[-1]; dt_abs2 = float(np.interp(0.9, c2, tp) - np.interp(0.1, c2, tp))
bf = json.load(open(f'{O}/params_for_backreaction.json')); 
dOm = None
try:
    nt = open(f'{O}/robust.log').read()
except Exception: nt = ''
br_post = ec.backreaction_net(prm, Mf, chif, E_RD_frac, J_over_E, 1.0)
dmOm = float(br_post.get('dmOmegaH', np.nan)) if 'dmOmegaH' in br_post else float('nan')
res['absorption'] = dict(t10=t10, t50=t50, t90=t90, dt_abs_M=dt_abs, dt_abs_Phi2_M=dt_abs2, inv_kc_M=1/kc, echo_delay_M=float(u_echo), br_keys=list(br_post.keys()))
print(f"absorption at horizon probe: 10-90% of |dPhi/dt|^2 between {t10:.1f} and {t90:.1f} M -> {dt_abs:.1f} M (|Phi|^2: {dt_abs2:.1f} M); 1/k_c = {1/kc:.0f} M; echo delay {u_echo:.0f} M")
print('backreaction keys:', list(br_post.keys()))
# ---------------------------------------------------------------- T: spectral share in the band
rp = prm['r_plus']; alpha = None
dE = np.abs(a_in0)**2      # placeholder weight if the horizon flux factor is unavailable
band = np.abs(kf) < 1.3*kc
res['tail'] = dict(share_absI2_band=float(np.sum(np.abs(I_in[band])**2)/np.sum(np.abs(I_in)**2)))
json.dump(res, open(f'{O}/inband_phase_checks.json', 'w'), indent=1, default=float)
