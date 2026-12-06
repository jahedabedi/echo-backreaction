#!/usr/bin/env python
"""Sensitivity of the survivor to the post-merger window (Appendix: window table and Fig. A3).
For the nominal run and the window variants (each a full pipeline run: ingoing packet, TD evolution, barrier data, spectra) it reports
  E_RD, the share of the ingoing packet spectrum |Phi_in|^2 inside the escape band |k| < 1.3 k_c, the survivor peak and face-on SNRs (Boltzmann, perfect)
  for the equal-energy normalisation (E_H = eps_E E_RD, eps_E = 1; the paper's convention) and for the equal-psi4 normalisation
  (linear propagation of the windowed psi4 without energy rescaling), and plots the horizon energy spectrum around the superradiant threshold."""
import os, sys, json, pickle, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
from pycbc.waveform import get_td_waveform
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('--runs', default='../runs'); ap.add_argument('--figdir', default='../runs/V0/figs'); A = ap.parse_args()
RUNS = [('V0', 'ramp centred on the strain peak, 8 $M_f$ (nominal)'), ('W_start0', 'ramp starts at the peak, 8 $M_f$'), ('W_start10', 'ramp starts 10 $M_f$ after the peak, 8 $M_f$'),
        ('W_len4', 'ramp centred, 4 $M_f$'), ('W_len16', 'ramp centred, 16 $M_f$')]
PS = ec.all_psds(HERE)
P = json.load(open(f'{A.runs}/V0/params.json')); SRC = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); ZS = P.get('redshift', 0.0); FLOW = P.get('f_lower', 20.0)      # strain scale from the run's own source: detector-frame masses (1+z) m, at the reference distance 410 Mpc
hp, hc = get_td_waveform(approximant='IMRPhenomT', mass1=SRC[0]*(1 + ZS), mass2=SRC[1]*(1 + ZS), spin1z=SRC[2], spin2z=SRC[3], distance=410.0, inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=FLOW)
sc = float(np.abs(hp.numpy() - 1j*hc.numpy()).max())
CASES = [('CE', 300.0, 410.0), ('LISA', 3e6, 3000.0), ('DECIGO', 1e5, 3000.0)]
def load(name):
    O = f'{A.runs}/{name}'; d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
    wf = d['omega']; kf = d['k']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq_fio = d['sqrt_fin_over_fout']; R_B = d['R_wall']; I_in = d['incident_psi4_spectrum_rstar_m20']
    S_E = d['echo_psi4_spectrum_equalE']; R_in = d['R_in_SN']
    Mf, chif, rs_wall0, rs_p = prm['M_f_Msun'], prm['chi_f'], prm['rstar_wall_M'], prm['rstar_ref_M']
    a_in0 = Atr*I_in*np.exp(1j*kf*rs_p); W0 = R_B*np.exp(-2j*kf*rs_wall0)*sq_fio; j0 = np.argmin(np.abs(wf - 0.5)); scaleE = (S_E*(1 - R_in*W0)/(T*W0*a_in0))[j0].real
    import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import echo_common as _ect; taper = _ect.edge_taper(wf)        # edge tapers at the ends of the stored frequency grid (0.25-0.28 and 0.70-0.75 for the GW150914-like run; the grid follows the threshold with spin)
    dEH = np.abs(I_in)**2                        # ingoing packet spectrum |Phi_in(omega)|^2 at r* = -20 M (equal-psi4 units); smooth across k = 0
    # the block pre_absorption_mapping must travel with the run: echo_common.backreaction_net() takes L_* and k_c from the hole before absorption stored in it (without it the mapping is applied to the remnant itself)
    return dict(pre_absorption_mapping=prm.get('pre_absorption_mapping'), E_net_over_gross=prm.get('E_net_over_gross', 1.0), wf=wf, kf=kf, T=T, sq_fio=sq_fio, R_B=R_B, a_in0=a_in0, scaleE=scaleE, taper=taper, Mf=Mf, chif=chif, ERD=P['E_RD_phys_Msun'], JE=prm['J_over_E_spectral'], dEH=dEH,
                tau0=prm.get('tau0_M'), wlen=prm.get('wlen_M'))
def survivor(R, Rw, scale, M_wall=None):
    Mw = R['Mf'] if M_wall is None else M_wall      # surface logarithm and k_c follow the remnant mass of the case (detector-frame mass at the quoted distance)
    br = ec.backreaction_net(R, Mw, R['chif'], R['ERD']/R['Mf'], R['JE'], 1.0)
    S = R['T']*Rw*np.exp(-2j*R['kf']*ec.wall_rstar(Mw, R['chif']))*R['sq_fio']*R['a_in0']*scale*R['taper']*ec.window(R['kf'], br['kc'])
    return S, br
def peak(R, S):
    wf = R['wf']; dw = wf[1] - wf[0]; br = ec.backreaction_net(R, R['Mf'], R['chif'], R['ERD']/R['Mf'], R['JE'], 1.0); ue = -2*br['rs_wall']; uu = np.arange(ue - 2500, ue + 2500, 1.0)
    out = np.zeros(len(uu), complex)
    for i0 in range(0, len(uu), 2000): us = uu[i0:i0+2000]; out[i0:i0+2000] = (np.exp(-1j*np.outer(us, wf)) @ (S*(-2/wf**2)))*dw/(2*np.pi)
    return float(np.abs(out).max())
def snr(R, S, det, M, D): return ec.snr(S*(-2/R['wf']**2), R['wf'], M, D, *PS[det], 0.5 if det in ec.SPACE else 0.25, sc, R['Mf'])
res = {}; spec = {}
for name, lab in RUNS:
    if not os.path.exists(f'{A.runs}/{name}/echo_spectra.npz'): print('missing', name); continue
    R = load(name); e = dict(label=lab, E_RD_Msun=R['ERD'], tau0=R['tau0'], wlen=R['wlen'])
    br = ec.backreaction_net(R, R['Mf'], R['chif'], R['ERD']/R['Mf'], R['JE'], 1.0); kc = br['kc']; band = np.abs(R['kf']) < 1.3*kc
    e['k_c'] = kc; e['L_star'] = br['Lstar']; e['band_share'] = float(R['dEH'][band].sum()/R['dEH'].sum()); e['J_over_E'] = R['JE']
    for norm, scale in (('equalE', R['scaleE']), ('equalPsi4', 1.0)):
        SB, _ = survivor(R, R['R_B'], scale); SP, _ = survivor(R, np.ones_like(R['wf']), scale)
        e[norm] = dict(peakB=peak(R, SB), peakP=peak(R, SP))
        for c in CASES:
            e[norm][f'snrB {c[0]} {c[1]:g}'] = snr(R, survivor(R, R['R_B'], scale, c[1])[0], *c); e[norm][f'snrP {c[0]} {c[1]:g}'] = snr(R, survivor(R, np.ones_like(R['wf']), scale, c[1])[0], *c)
    res[name] = e; spec[name] = (R['kf']/kc, R['dEH']*R['scaleE']**2, R['wf'])
ref = res['V0']
for name, e in res.items():
    for norm in ('equalE', 'equalPsi4'):
        e[norm]['peak_rel_nominal'] = e[norm]['peakB']/ref['equalE']['peakB']; e[norm]['snr_rel_nominal'] = e[norm]['snrB CE 300']/ref['equalE']['snrB CE 300']
        e[norm]['PB_snr'] = [e[norm][f'snrP {c[0]} {c[1]:g}']/e[norm][f'snrB {c[0]} {c[1]:g}'] for c in CASES]
    print(f"{name:10s} E_RD={e['E_RD_Msun']:.3f} band share={e['band_share']:.2e} L*={e['L_star']:.2f} | eqE: peak {e['equalE']['peakB']:.3e} ({e['equalE']['peak_rel_nominal']:.3f}) SNR CE300 {e['equalE']['snrB CE 300']:.2f} "
          f"P/B {min(e['equalE']['PB_snr']):.3f}-{max(e['equalE']['PB_snr']):.3f} | eqPsi4: peak rel {e['equalPsi4']['peak_rel_nominal']:.3f}, SNR rel {e['equalPsi4']['snr_rel_nominal']:.3f}")
json.dump(res, open(f'{A.figdir}/window_sensitivity.json', 'w'), indent=1, default=float)
# ---------------- figure: horizon energy spectrum around the threshold
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False})
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8)); fig.subplots_adjust(wspace=0.32)
kc0 = ref['k_c']; mOm = spec['V0'][2][0] - spec['V0'][0][0]*kc0
for (name, lab), col in zip(RUNS, ['k', 'C0', 'C3', 'C2', 'C1']):
    if name not in spec: continue
    x, y, w = spec[name]; ls = '-' if name == 'V0' else '--'
    axs[0].semilogy(w, y/spec['V0'][1].max(), color=col, lw=1.3 if name == 'V0' else 0.9, ls=ls, label=lab)
    sel = np.abs(x) < 6; axs[1].plot(x[sel], y[sel]/np.interp(0, *spec['V0'][:2]), color=col, lw=1.3 if name == 'V0' else 0.9, ls=ls)
for ax in axs: ax.axvspan(*( (mOm - 1.3*kc0, mOm + 1.3*kc0) if ax is axs[0] else (-1.3, 1.3)), color='C2', alpha=0.15, lw=0)
axs[0].axvline(mOm, color='0.4', lw=0.6, ls=':'); axs[0].set_xlim(0.25, 0.75); axs[0].set_ylim(1e-4, 2); axs[0].set_xlabel(r'$M_f\omega$'); axs[0].set_ylabel(r'$|\tilde\Phi_{\rm in}|^2$ (equal energy, norm.)')
axs[0].text(mOm, 1.2, r' $m\Omega_H$', fontsize=6.5, color='0.3'); axs[0].legend(loc='lower center', fontsize=5.6)
axs[1].set_xlabel(r'$k/k_c=(\omega-m\Omega_H)/k_c$'); axs[1].set_ylabel(r'$|\tilde\Phi_{\rm in}|^2$ / nominal at $k=0$'); axs[1].axvline(0, color='0.4', lw=0.6, ls=':')
axs[0].text(-0.17, 1.04, 'a', transform=axs[0].transAxes, fontweight='bold', fontsize=10); axs[1].text(-0.17, 1.04, 'b', transform=axs[1].transAxes, fontweight='bold', fontsize=10)
fig.savefig(f'{A.figdir}/figA3_threshold_spectrum.png', dpi=220, bbox_inches='tight'); print('->', f'{A.figdir}/figA3_threshold_spectrum.png')
