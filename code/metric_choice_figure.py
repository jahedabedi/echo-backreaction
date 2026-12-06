#!/usr/bin/env python
"""Which Kerr metric carries the first reflection?  Two evaluations of the filtered first reflection (survivor) for a source:
  pre   : everything (barrier, threshold, Boltzmann factor, surface, escape band) on the hole BEFORE absorption (M_i, chi_i) -> run I0 / IG
          (kerr_echo_pipeline.py --absorbing-hole --remnant-mass M_i --remnant-chi chi_i; the bracket of Sec. III)
  post  : everything on the settled remnant (M_f, chi_f), with k_c, L* from the mapping of the absorption                      -> run V0 / GW231123 (paper default)
Both use the same layer (k_c of the default run).  Writes <post>/figs/metric_choice.json and, for the first pair, <post>/figs/fig_metric_choice.png.
Usage: python metric_choice_figure.py [--pairs ../runs/I0 ../runs/V0 ../runs/IG ../runs/GW231123] [--figdir ../runs/V0/figs]"""
import os, sys, json, argparse, warnings; warnings.filterwarnings('ignore')
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
from pycbc.waveform import get_td_waveform
ap = argparse.ArgumentParser(); ap.add_argument('--pairs', nargs='+', default=['../runs/I0', '../runs/V0', '../runs/IG', '../runs/GW231123']); ap.add_argument('--figdir', default='../runs/V0/figs')
A = ap.parse_args(); assert len(A.pairs) % 2 == 0
MSUN_S = 4.925491025543576e-06; PS = ec.all_psds(HERE); DETS = ['aLIGO O4', 'A+', 'ET-D', 'CE']

def load(O):
    d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
    ZS = P.get('redshift', 0.0); Mf, chif, TH = prm['M_f_Msun'], prm['chi_f'], prm['T_H_over_Minv']
    wf = d['omega']; kf = d['k']; mOm = float(wf[0] - kf[0]); T = d['T_SN_to_psi4inf']; sq = d['sqrt_fin_over_fout']
    a_in0 = d['A_trans']*d['incident_psi4_spectrum_rstar_m20']*np.exp(1j*kf*prm['rstar_ref_M']); W0 = d['R_wall']*np.exp(-2j*kf*prm['rstar_wall_M'])*sq
    j0 = np.argmin(np.abs(kf - 0.02)); scaleE = (d['echo_psi4_spectrum_equalE']*(1 - d['R_in_SN']*W0)/(T*W0*a_in0))[j0].real
    br = ec.backreaction_net(prm, Mf, chif, P['E_RD_phys_Msun']/Mf, prm['J_over_E_spectral'], 1.0, M_wall_msun=ec.wall_mass(Mf, ZS))
    cs = lambda v: (lambda x, a=CubicSpline(wf, v.real), b=CubicSpline(wf, v.imag): a(x) + 1j*b(x))
    return dict(O=O, P=P, prm=prm, Mf=Mf, chif=chif, TH=TH, mOm=mOm, kc=br['kc'], rsw=ec.wall_rstar(Mf, chif, ec.wall_mass(Mf, ZS)), T=cs(T), a=cs(a_in0), sq=CubicSpline(wf, sq), scaleE=scaleE, ZS=ZS, br=br)

def survivor(R, mOm_band, TH_band, kc):
    """FT of h/|h|_peak of the single filtered reflection; band and Boltzmann factor centred on mOm_band (in the frequency units of run R)."""
    k = np.arange(-1.31*kc, 1.31*kc, 1e-7); w = mOm_band + k
    W = np.exp(-np.abs(k)/(2*TH_band))*np.exp(-2j*(w - R['mOm'])*R['rsw'])          # surface phase uses the horizon-frame frequency of the hole that carries the wave
    return w, R['T'](w)*W*R['sq'](w)*R['a'](w)*R['scaleE']*ec.window(k, kc, 'raised-cosine')*(-2/w**2)

def envelope(w, h, Mf, ue_M):
    u = np.arange(ue_M - 1500.0, ue_M + 1500.0, 1.0); dw = w[1] - w[0]; out = np.zeros(len(u), complex)
    for i in range(0, len(u), 500): out[i:i+500] = (np.exp(-1j*np.outer(u[i:i+500], w)) @ h)*dw/(2*np.pi)
    e = np.abs(out); sel = np.abs(u - ue_M) < 80; jm = sel.nonzero()[0][np.argmin(e[sel])]
    L = e[(u > u[jm] - 600) & (u < u[jm])].max(); Rr = e[(u > u[jm]) & (u < u[jm] + 600)].max()
    return u, e, float(e.max()), float(e[jm]/min(L, Rr))

OUT = {}; FIGDATA = None
for O_pre, O_post in zip(A.pairs[0::2], A.pairs[1::2]):
    R0, R1 = load(O_pre), load(O_post); P1 = R1['P']; assert R1['prm'].get('pre_absorption_mapping', {}).get('settled_is_remnant'), f'{O_post} is not a settled-remnant run'
    assert R0['P'].get('absorbing_hole'), f'{O_pre} is not an evaluation on the absorbing hole'
    _blk = R1['prm']['pre_absorption_mapping']; R0['kc_own'] = R0['kc']; R0['kc'] = _blk['kc_pre_units']*R0['Mf']*_blk['ratio']/R1['Mf']   # the SAME layer (k_c of the default run), in the units of run O_pre (its mass is M_i up to rounding)
    ratio = R1['Mf']/R0['Mf']; SRC = R0['P'].get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); ZS = R0['ZS']; FLOW = R0['P'].get('f_lower', 20.0)
    hp, hc = get_td_waveform(approximant='IMRPhenomT', mass1=SRC[0]*(1 + ZS), mass2=SRC[1]*(1 + ZS), spin1z=SRC[2], spin2z=SRC[3], distance=SRC[4], inclination=0.0, coa_phase=0.0, delta_t=1/8192, f_lower=FLOW)
    hpk = float(np.abs(hp.numpy() - 1j*hc.numpy()).max())
    cases = {'pre': (R0, R0['mOm'], R0['TH'], R0['kc']),                                   # evaluation on the hole before absorption (run I0 / IG)
             'post': (R1, R1['mOm'], R1['TH'], R1['kc'])}                                  # evaluation on the remnant (run V0 / GW231123, default)
    res = {}
    for name, (R, m_, T_, kc_) in cases.items():
        w, h = survivor(R, m_, T_, kc_); Ms = R['Mf']*MSUN_S; f = w/(2*np.pi*Ms)
        u, e, pk, dip = envelope(w, h, R['Mf'], -2*R['rsw'])
        sn = {}
        for det in DETS:
            fP, SP = PS[det]; ok = (f > fP[0]) & (f < fP[-1]); sn[det] = float(np.sqrt(4*0.25*np.trapezoid((hpk*Ms*np.abs(h[ok]))**2/np.interp(f[ok], fP, SP), f[ok])))
        res[name] = dict(run=R['O'], peak_over_hpeak=pk, dip_depth=dip, snr=sn, band_centre_f_Hz=float(m_/(2*np.pi*Ms)), f_c_Hz=float(kc_/(2*np.pi*Ms)), t_env_s=((u + 2*R['rsw'])*Ms).tolist()[::10], env=(e/1e-4).tolist()[::10])
    # transmission zero of the post-absorption barrier in the frame of the pre-absorption hole
    kgrid = np.linspace(-4.5, 4.5, 1801)*R1['kc']; wpre = R0['mOm']*ratio + kgrid; Tn = np.abs(R1['T'](wpre)); To = np.abs(R0['T'](wpre/ratio))
    jz = np.argmin(Tn); jo = np.argmin(To)
    summ = dict(ratio_Mpost_over_Mpre=ratio, threshold_shift_over_kc=float((R1['mOm'] - R0['mOm']*ratio)/R1['kc']), zero_Tnew_at_k_over_kc_pre=float(kgrid[jz]/R1['kc']), zero_Told_at_k_over_kc_pre=float(kgrid[jo]/R1['kc']),
                peak_post_over_pre=res['post']['peak_over_hpeak']/res['pre']['peak_over_hpeak'], snr_post_over_pre={d: res['post']['snr'][d]/res['pre']['snr'][d] for d in DETS})
    key = os.path.basename(O_post.rstrip('/')); OUT[key] = dict(pre_run=O_pre, post_run=O_post, cases={n: {k: v for k, v in r.items() if k not in ('t_env_s', 'env')} for n, r in res.items()}, summary=summ)
    print(f"{key}: M'/M_f = {ratio:.4f}, shift {summ['threshold_shift_over_kc']:+.2f} k_c; peak/|h|pk pre {res['pre']['peak_over_hpeak']:.3e} post {res['post']['peak_over_hpeak']:.3e} (x{summ['peak_post_over_pre']:.2f});"
          f" dip pre {res['pre']['dip_depth']:.3f} post {res['post']['dip_depth']:.3f}; O4 SNR pre {res['pre']['snr']['aLIGO O4']:.4f} post {res['post']['snr']['aLIGO O4']:.4f};"
          f" zero of T_new at {summ['zero_Tnew_at_k_over_kc_pre']:+.2f} k_c of the old frame (old zero {summ['zero_Told_at_k_over_kc_pre']:+.2f})")
    if FIGDATA is None: FIGDATA = (res, kgrid/R1['kc'], Tn, To, R1, R0, ratio)
os.makedirs(A.figdir, exist_ok=True); json.dump(OUT, open(f'{A.figdir}/metric_choice.json', 'w'), indent=1)
# ---- figure (first pair)
res, x, Tn, To, R1, R0, ratio = FIGDATA
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7)); fig.subplots_adjust(wspace=0.32)
ax[0].plot(x, To, 'k', lw=1.3, label=r'$|\mathcal{T}|$, hole before absorption $(M_i,\chi_i)$')
ax[0].plot(x, Tn, 'C3', lw=1.3, label=r'$|\mathcal{T}|$, remnant $(M_f,\chi_f)$')
sc = 0.9*max(To.max(), Tn.max()); kN = x*R1['kc'] - (R1['mOm'] - R0['mOm']*ratio)
ax[0].plot(x, sc*ec.window(x*R1['kc'], R1['kc'], 'raised-cosine'), 'C0--', lw=1, label=r'band $S$, hole before absorption')
ax[0].plot(x, sc*ec.window(kN, R1['kc'], 'raised-cosine'), 'C2:', lw=1.3, label=r'band $S$, remnant')
ax[0].set_xlabel(r'$(\omega-m\Omega_H^{(i)})/k_c$'); ax[0].set_ylabel(r'$|\mathcal{T}(\omega)|$'); ax[0].legend(fontsize=5.6, frameon=False, loc='upper left')
ax[0].set_title('(a) barrier transmission across the band', loc='left', fontsize=8)
lab = {'pre': 'hole before absorption', 'post': 'remnant (default)'}
col = {'pre': 'k', 'post': 'C3'}
for n in ('pre', 'post'): ax[1].plot(res[n]['t_env_s'], res[n]['env'], color=col[n], lw=1.2, label=lab[n])
ax[1].set_xlabel(r'time after $u_e=\Delta t_{\rm echo}$ [s]'); ax[1].set_ylabel(r'$|h|/|h|_{\rm peak}\times10^{4}$'); ax[1].legend(fontsize=5.6, frameon=False, loc='upper right'); ax[1].set_ylim(top=1.28*max(max(res[n]['env']) for n in ('pre', 'post')))   # head-room so the legend does not cover the humps
ax[1].set_title('(b) first-reflection survivor (zero-phase filter)', loc='left', fontsize=8)
for a_ in ax: a_.spines[['top', 'right']].set_visible(False); a_.tick_params(labelsize=7); a_.xaxis.label.set_size(7.5); a_.yaxis.label.set_size(7.5)
fig.savefig(f'{A.figdir}/fig_metric_choice.png', dpi=300, bbox_inches='tight'); print('saved', f'{A.figdir}/fig_metric_choice.png')
