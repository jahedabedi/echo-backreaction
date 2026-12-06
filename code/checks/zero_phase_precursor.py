#!/usr/bin/env python
"""How acausal is the zero-phase survivor?  (Appendix on filter robustness.)
For the single-reflection survivor filtered with the adopted zero-phase raised cosine this script measures, for V0 and GW231123,
  * the fraction of the radiated energy, int |dh/du|^2 du, that arrives before the merger peak (u < 0), which no causal response can produce
    (the fraction of int |h|^2 du is stored as well; the two agree to 1% of their value because the signal is narrow-band),
  * the fraction that arrives before the earliest arrival of a response generated inside the layer.  The layer is defined on the hole BEFORE absorption
    (from its surface r_*^{wall,i} to the equal-area sphere r_*(r_eq)), while the first reflection is evaluated on the remnant, whose surface lies elsewhere.
    Two placements are therefore reported: the layer of the hole before absorption, earliest arrival u = -2 r_*(r_eq), and the thickness L_* laid off from
    the surface of the remnant (an additional prescription), earliest arrival u_e - 2 L_*,
  * the fraction before u_e (by symmetry close to one half),
and compares the lengths involved: tortoise wavelength of the retained band, L_*, the cavity depth |r_*^wall|, and the
frequency-dependent delay of the barrier transmission across the band (d arg T / d omega).
Same construction of the survivor as imr_echo_figure.py.  Output: checks/evidence/zero_phase_precursor.json"""
import os, sys, json
import numpy as np
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); sys.path.insert(0, CODE); import echo_common as ec

def one(O):
    d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
    ZS = P.get('redshift', 0.0)
    wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq = d['sqrt_fin_over_fout']; I_in = d['incident_psi4_spectrum_rstar_m20']
    Mf, chif, rs_p, TH = prm['M_f_Msun'], prm['chi_f'], prm['rstar_ref_M'], prm['T_H_over_Minv']; mOm = float(wf[0] - kf[0])
    a_in0 = Atr*I_in*np.exp(1j*kf*rs_p)
    br = ec.backreaction_net(prm, Mf, chif, P['E_RD_phys_Msun']/Mf, prm['J_over_E_spectral'], 1.0, M_wall_msun=ec.wall_mass(Mf, ZS)); kc = br['kc']; rsw = ec.wall_rstar(Mf, chif, ec.wall_mass(Mf, ZS)); ue = -2*br['rs_wall']
    Lstar = np.pi/kc
    def cspl(v): return (lambda x, a=CubicSpline(wf, v.real), b=CubicSpline(wf, v.imag): a(x) + 1j*b(x))
    k_ = np.arange(-1.31*kc, 1.31*kc, 1e-6*min(1.0, kc/7.15e-3)); w_ = mOm + k_
    S = ec.window(k_, kc, 'raised-cosine'); Tw = cspl(T)(w_)
    H = Tw*np.exp(-np.abs(k_)/(2*TH))*np.exp(-2j*k_*rsw)*CubicSpline(wf, sq)(w_)*cspl(a_in0)(w_)*S*(-2/w_**2)
    span = 14*Lstar; u = np.arange(ue - span, ue + span, 2.0); h = np.zeros(len(u), complex); hd = np.zeros(len(u), complex); dw = w_[1] - w_[0]
    for i0 in range(0, len(u), 500):
        E_ = np.exp(-1j*np.outer(u[i0:i0+500], w_)); h[i0:i0+500] = (E_ @ H)*dw/(2*np.pi); hd[i0:i0+500] = (E_ @ (-1j*w_*H))*dw/(2*np.pi)      # strain and its u-derivative
    e2 = np.abs(hd)**2; tot = e2.sum(); s2 = np.abs(h)**2      # e2: energy flux (dE/du proportional to |dh/du|^2); s2: squared strain
    frac = lambda cond: float(e2[cond].sum()/tot); frac_s = lambda cond: float(s2[cond].sum()/s2.sum())
    top_pre = float(br['rs_new']) if 'rs_wall_pre' in br else float(rsw + Lstar); wall_pre = float(br.get('rs_wall_pre', rsw))      # layer of the hole before absorption, units of M_f
    assert abs((top_pre - wall_pre) - Lstar) < 1e-6*Lstar
    u_pre, u_tr = -2*top_pre, ue - 2*Lstar      # earliest arrival of a response from inside the layer: layer of the hole before absorption / thickness laid off from the remnant surface
    # frequency-dependent delay of the barrier transmission across the band (the pi jump at k = 0 removed)
    ph = np.unwrap(np.angle(Tw)); sel = np.abs(k_) > 0.05*kc; delay = np.gradient(ph, w_)
    neg, pos = sel & (k_ < 0), sel & (k_ > 0)
    return dict(run=os.path.basename(O), chi_f=chif, kc=float(kc), Lstar_M=float(Lstar), ue_M=float(ue), rs_wall_M=float(rsw), ue_kc=float(ue*kc),
                layer_top_rstar_M=float(rsw + Lstar), layer_top_pre_rstar_M=top_pre, rs_wall_pre_M=wall_pre, u_layer_pre_M=float(u_pre), u_layer_transported_M=float(u_tr),
                frac_before_layer_pre=frac(u < u_pre), frac_strain_norm_before_merger_peak=frac_s(u < 0), frac_strain_norm_before_ue_minus_2Lstar=frac_s(u < u_tr),
                energy_measure='int |dh/du|^2 du', band_min_wavelength_over_Lstar=float(2/1.3), band_min_wavelength_M=float(2*np.pi/(1.3*kc)),
                frac_before_merger_peak=frac(u < 0), frac_before_ue_minus_2Lstar=frac(u < ue - 2*Lstar), frac_before_ue_minus_Lstar=frac(u < ue - Lstar),
                frac_before_ue=frac(u < ue), frac_outside_grid_check=float((e2[:50].sum() + e2[-50:].sum())/tot),
                barrier_delay_M=dict(min=float(delay[sel].min()), max=float(delay[sel].max()), mean_neg=float(delay[neg].mean()), mean_pos=float(delay[pos].mean())))

if __name__ == '__main__':
    out = {r: one(os.path.join(CODE, '..', 'runs', r)) for r in ('V0', 'GW231123')}
    os.makedirs(os.path.join(HERE, 'evidence'), exist_ok=True); json.dump(out, open(os.path.join(HERE, 'evidence', 'zero_phase_precursor.json'), 'w'), indent=1)
    for r, v in out.items(): print(r, json.dumps(v))
