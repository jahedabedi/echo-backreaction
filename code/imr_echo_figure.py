#!/usr/bin/env python
"""Fig. 1: the IMR signal followed by the backreaction-filtered echo of a re-formed Boltzmann surface (IMRPhenomT, face-on),
left column GW150914-like (410 Mpc), right column GW231123-like (2.2 Gpc, z = 0.39; optional --run2).
Rows: (a,b) h_+ of IMR + echo (echo multiplied by SCALE); (c,d) zoom on the first echo: envelopes of the re-formed signal and of the
single-reflection survivor, causal and zero-phase filters (dip check); (e,f) true envelopes |h| (log scale).  The envelope for the zero-phase reference filter is drawn dotted in every panel, from the start of the ingoing packet (tau0) on.
Strain in units of the merger peak |h|_peak; time from the |h_22| peak.  Only the Boltzmann surface is used (a perfect wall is ergoregion-unstable)."""
import os, sys, json, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
from pycbc.waveform import get_td_waveform
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('--run', default='../runs/V0'); ap.add_argument('--run2', default='../runs/GW231123'); ap.add_argument('--figdir', default='../runs/V0/figs')
ap.add_argument('--scale', type=float, nargs=2, default=(1000.0, 300.0)); ap.add_argument('--phi0', type=float, default=0.0)
ap.add_argument('--tmax', type=float, nargs=2, default=(6.0, 30.0)); ap.add_argument('--ta', type=float, nargs=2, default=(1.25, 7.0))
ap.add_argument('--b-window', type=float, nargs=4, default=(0.3, 0.45, 1.6, 2.4)); A = ap.parse_args()
MSUN_S = 4.925491025543576e-06

def compute(O, tmax):
    d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
    ZS = P.get('redshift', 0.0); SRC = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); FLOW = P.get('f_lower', 20.0)
    wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq = d['sqrt_fin_over_fout']; I_in = d['incident_psi4_spectrum_rstar_m20']
    S_E = d['echo_psi4_spectrum_equalE']; R_B0 = d['R_wall']
    Mf, chif, rs_wall0, rs_p, TH = prm['M_f_Msun'], prm['chi_f'], prm['rstar_wall_M'], prm['rstar_ref_M'], prm['T_H_over_Minv']; mOm = float(wf[0] - kf[0])
    a_in0 = Atr*I_in*np.exp(1j*kf*rs_p); W0 = R_B0*np.exp(-2j*kf*rs_wall0)*sq; j0 = np.argmin(np.abs(wf - mOm - 0.02)); scaleE = (S_E*(1 - R_in*W0)/(T*W0*a_in0))[j0].real
    br = ec.backreaction_net(prm, Mf, chif, P['E_RD_phys_Msun']/Mf, prm['J_over_E_spectral'], 1.0, M_wall_msun=ec.wall_mass(Mf, ZS)); kc = br['kc']; rsw = ec.wall_rstar(Mf, chif, ec.wall_mass(Mf, ZS)); ue = -2*br['rs_wall']
    def cspl(v): return (lambda x, a=CubicSpline(wf, v.real), b=CubicSpline(wf, v.imag): a(x) + 1j*b(x))
    # zero-phase raised cosine (the paper's reference, |k| < 1.3 k_c) and the causal (minimum-phase) Butterworth filter of the same width (+-6 k_c)
    G = {}
    for kind, half in (('raised-cosine', 1.31), ('causal-butterworth', 6.0)):
        k_ = np.arange(-half*kc, half*kc, 1e-6*min(1.0, kc/7.15e-3)); w_ = mOm + k_
        G[kind] = dict(k=k_, w=w_, T=cspl(T)(w_), Rs=cspl(R_in*sq)(w_), a=cspl(a_in0)(w_), sq=CubicSpline(wf, sq)(w_), S=ec.window(k_, kc, kind))
    def spec(kind='causal-butterworth', mode='single'):
        g = G[kind]; k_ = g['k']; W = np.exp(-np.abs(k_)/(2*TH))*np.exp(1j*A.phi0)*np.exp(-2j*k_*rsw); loop = g['Rs']*W
        H = g['T']*W*g['sq']*g['a']*scaleE*g['S']*(-2/g['w']**2)                       # strain spectrum (FT of h/|h|_peak)
        if mode == 'reformed': H = H/(1 - loop)
        return H, g['w']
    Ms = Mf*MSUN_S; u = np.arange(-200.0, tmax/Ms, 2.0)
    def to_time(Hw):
        H, w = Hw; out = np.zeros(len(u), complex); dw = w[1] - w[0]
        for i0 in range(0, len(u), 500): out[i0:i0+500] = (np.exp(-1j*np.outer(u[i0:i0+500], w)) @ H)*dw/(2*np.pi)
        return out
    hB = to_time(spec()); hB0 = to_time(spec('raised-cosine')); hBr = to_time(spec(mode='reformed')); hBr0 = to_time(spec('raised-cosine', 'reformed'))
    hw = 450.0*7.15e-3/kc
    def dip(h, c):
        e = np.abs(h); j = np.where(np.abs(u - c) < hw/3)[0]; jm = j[np.argmin(e[j])]; L = e[(u > u[jm] - hw) & (u < u[jm])].max(); R = e[(u > u[jm]) & (u < u[jm] + hw)].max()
        return dict(u_min_minus_ue=float(u[jm] - ue), depth=float(e[jm]/min(L, R)), hump_L=float(L), hump_R=float(R))
    DIP = {nm: dip(h, ue) for nm, h in (('single_B_zero', hB0), ('reformed_B_zero', hBr0))}
    def dip_between_lobes(h):      # causal filter: the dip is the envelope minimum BETWEEN the two main lobes (same definition as robustness_checks.py)
        e = np.abs(h); sel = (u > ue - 2*hw) & (u < ue + 4*hw); us, es = u[sel], e[sel]
        pk = [i for i in range(1, len(es) - 1) if es[i] >= es[i-1] and es[i] >= es[i+1] and es[i] > 0.2*es.max()]
        pk = sorted(pk, key=lambda i: -es[i]); i1 = pk[0]; i2 = next(i for i in pk[1:] if abs(us[i] - us[i1]) > hw/2); lo, hi = sorted((i1, i2))
        jm = lo + int(np.argmin(es[lo:hi+1]))
        return dict(u_min_minus_ue=float(us[jm] - ue), depth=float(es[jm]/min(es[lo], es[hi])), hump_L=float(es[lo]), hump_R=float(es[hi]))
    DIP.update({nm: dip_between_lobes(h) for nm, h in (('single_B_causal', hB), ('reformed_B_causal', hBr))})
    _m = (u > -200) & (u < 2*ue); DIFF2UE = dict(max_abs_diff_over_single_peak=float(np.abs(hBr - hB)[_m].max()/np.abs(hB).max()),
                                                  rel_norm_diff=float(np.sqrt(np.sum(np.abs(hBr - hB)[_m]**2)/np.sum(np.abs(hB)[_m]**2))))   # re-formed vs single reflection before 2 u_e
    hp, hc = get_td_waveform(approximant='IMRPhenomT', mass1=SRC[0]*(1 + ZS), mass2=SRC[1]*(1 + ZS), spin1z=SRC[2], spin2z=SRC[3], distance=SRC[4], inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=FLOW)
    ti = hp.sample_times.numpy(); hi = hp.numpy() - 1j*hc.numpy(); pk = np.abs(hi).max(); ti = ti - ti[np.argmax(np.abs(hi))]; hi = hi/pk
    out = dict(u=u, ts=u*Ms, t0=prm.get('tau0_M', -4.0)*Ms, tue=ue*Ms, ti=ti, hi=hi, hB=hB, hB0=hB0, hBr=hBr, hBr0=hBr0, chif=chif, post='post_absorption_of' in P, D=SRC[4], z=ZS,
               num=dict(peak_surv_B_zero_phase=float(np.abs(hB0).max()), h_peak=float(pk), u_e_s=float(ue*Ms), peak_surv_B=float(np.abs(hB).max()), peak_reformed_B=float(np.abs(hBr).max()),
                        peak_reformed_B_zero_phase=float(np.abs(hBr0).max()), reformed_over_single_peak=float(np.abs(hBr).max()/np.abs(hB).max()), phi0=A.phi0, tmax_s=tmax, dip=DIP, diff_before_2ue=DIFF2UE,
                        E_net_over_gross=prm.get('E_net_over_gross', P.get('E_net_over_gross'))))
    print(O, {k: (round(v['u_min_minus_ue']), round(v['depth'], 3)) for k, v in DIP.items()}, f"|h|_peak={pk:.3e}, survivor peak {np.abs(hB).max():.3e}, re-formed {np.abs(hBr).max():.3e}, u_e={ue*Ms:.3f} s")
    return out

RUNS = [compute(A.run, A.tmax[0])] + ([compute(A.run2, A.tmax[1])] if A.run2 and os.path.exists(f'{A.run2}/echo_spectra.npz') else [])
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False})
nc = len(RUNS); fig = plt.figure(figsize=(6.0*nc, 8.2)); gs = fig.add_gridspec(3, nc, hspace=0.42, wspace=0.22)
NAMES = ['GW150914-like', 'GW231123-like']; LET = 'abcdef'
for c, R in enumerate(RUNS):
    sc_, ta, tue, ts, ti, hi = A.scale[c], A.ta[c], R['tue'], R['ts'], R['ti'], R['hi']
    _c = r"\chi'" if R.get('post') else r'\chi_f'
    ttl = f"{NAMES[c]}: ${_c}={R['chif']:.2f}$, {R['D']/1e3:.2g} Gpc" if R['D'] >= 1000 else f"{NAMES[c]}: ${_c}={R['chif']:.2f}$, {R['D']:.0f} Mpc"
    ax = fig.add_subplot(gs[0, c]); sel = (ti > -0.1*ta) & (ti < ta)
    ax.plot(ti[sel], hi.real[sel], color='k', lw=0.7, label='IMR (IMRPhenomT), $h_+$'); m = (ts > 0.0) & (ts < ta)
    ax.plot(ts[m], sc_*R['hBr'].real[m], color='C0', lw=0.5, label=rf'echo, re-formed Boltzmann surface ($\phi_0={A.phi0:g}$) $\times{sc_:g}$')
    zp = ts >= R['t0']; m0 = zp & (ts < ta); e0 = sc_*np.abs(R['hBr0'])     # zero-phase reference filter: envelope, as in panels (c, d); not drawn before the ingoing packet starts (window opening tau0): that part cannot come from a causal response
    ax.plot(ts[m0], e0[m0], color='k', lw=0.9, ls=':', label=rf'same with the zero-phase filter, envelope $\times{sc_:g}$'); ax.plot(ts[m0], -e0[m0], color='k', lw=0.9, ls=':')
    for j_ in range(1, int(ta/tue) + 1): ax.axvline(j_*tue, color='0.5', lw=0.6, ls=':')
    ax.text(tue, 1.05, r' $\Delta t_{\rm echo}$', fontsize=6.5, color='0.35', va='bottom')
    ax.set_xlim(-0.1*ta, ta); ax.set_ylim(-1.15, 1.3); ax.set_xlabel('time from merger peak [s]'); ax.set_ylabel(r'$h_+/|h|_{\rm peak}$'); ax.legend(loc='upper right', fontsize=6.2)
    ax.set_title(ttl, loc='left', fontsize=8); ax.text(-0.1, 1.06, LET[c], transform=ax.transAxes, fontweight='bold', fontsize=10)
    ax2 = fig.add_subplot(gs[1, c]); bw = A.b_window[2*c:2*c+2]; m2 = (ts >= 0.0) & (ts < tue + bw[1])        # panels (c, d) start at the merger peak, t = 0
    ax2.plot(ts[m2], sc_*R['hBr'].real[m2], color='C0', lw=0.4, alpha=0.6)
    ax2.plot(ts[m2], sc_*np.abs(R['hBr'][m2]), color='C0', lw=1.3, label='re-formed Boltzmann, causal filter')
    ax2.plot(ts[m2], sc_*np.abs(R['hB'][m2]), color='C3', lw=0.9, ls='--', label='single reflection, causal filter')
    ax2.plot(ts[m2 & zp], sc_*np.abs(R['hBr0'][m2 & zp]), color='k', lw=1.0, ls=':', label='re-formed Boltzmann, zero-phase filter (reference)')
    ax2.axvline(tue, color='0.5', lw=0.6, ls=':'); ax2.axvline(2*tue, color='0.5', lw=0.6, ls=':'); ax2.set_xlim(0.0, tue + bw[1])
    ymx = sc_*np.abs(R['hBr'][m2]).max(); ax2.set_ylim(-0.7*ymx, 1.6*ymx)
    ax2.set_xlabel('time from merger peak [s]'); ax2.set_ylabel(rf'$h_+/|h|_{{\rm peak}}\ \times{sc_:g}$'); ax2.legend(loc='upper left', fontsize=5.8)
    ax2.set_title('first echo and its envelope dip', fontsize=7, loc='left'); ax2.text(-0.1, 1.06, LET[nc + c], transform=ax2.transAxes, fontweight='bold', fontsize=10)
    ax3 = fig.add_subplot(gs[2, c]); tm = R['num']['tmax_s']; si = (ti > -0.02*tm) & (ti < tm)
    ax3.semilogy(ti[si], np.abs(hi[si]), color='k', lw=0.8, label='IMR')
    mm = ts > tue - 0.15*tue
    ax3.semilogy(ts[mm], np.abs(R['hB'][mm]), color='C3', lw=0.8, ls='--', label='single reflection (survivor)')
    ax3.semilogy(ts[mm], np.abs(R['hBr'][mm]), color='C0', lw=0.8, label=rf're-formed Boltzmann surface ($\phi_0={A.phi0:g}$)')
    m3 = zp & (ts < tm); ax3.semilogy(ts[m3], np.abs(R['hBr0'][m3]), color='k', lw=0.9, ls=':', label='re-formed Boltzmann, zero-phase filter (reference)')
    ax3.set_xlim(-0.02*tm, tm); ax3.set_ylim(1e-6, 2); ax3.set_xlabel('time from merger peak [s]'); ax3.set_ylabel(r'$|h|/|h|_{\rm peak}$ (true amplitude)'); ax3.legend(loc='upper right', fontsize=5.8)
    ax3.text(-0.1, 1.06, LET[2*nc + c], transform=ax3.transAxes, fontweight='bold', fontsize=10)
fig.savefig(f'{A.figdir}/fig0_imr_echo.png', dpi=220, bbox_inches='tight')
J = dict(RUNS[0]['num'], h_peak_410Mpc=RUNS[0]['num']['h_peak'], scale=A.scale[0])
if nc > 1: J['event2'] = dict(RUNS[1]['num'], scale=A.scale[1])
json.dump(J, open(f'{A.figdir}/fig0_imr_echo.json', 'w'), indent=1)
print('->', f'{A.figdir}/fig0_imr_echo.png')
