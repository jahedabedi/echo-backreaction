#!/usr/bin/env python
"""Re-formed reflecting surface: after the first (backreaction-filtered) reflection the in-band wave keeps bouncing between the barrier
and a surface that re-forms at a Planck distance outside the settled horizon, building up the cavity (ergoregion) modes of
Maggio, Cardoso, Dolan & Pani (2019).  Signal after N round trips:  H_N = H_surv (1 - loop^N)/(1 - loop),  loop = R_BH W.
  Boltzmann surface: |loop| < 1, H_inf = H_surv/(1 - loop) (converges within a few round trips).
  Perfect surface:   |loop| = sqrt(1 - Gamma) ~ 1 (> 1 for k < 0): no N -> inf limit in linear theory; SNR is given versus N.
Backgrounds: --run ../runs/V0 and --run2 ../runs/GW231123 (default: evaluation on the remnant = hole after absorption); the runs on the hole before absorption (../runs/I0, ../runs/IG) give the bracket.
Outputs runs/<run>/reformed_cavity.json and (V0) the figure figs/fig_reformed_cavity.png."""
import os, sys, json, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
from pycbc.waveform import get_td_waveform
ap = argparse.ArgumentParser(); ap.add_argument('--run', default='../runs/V0'); ap.add_argument('--figdir', default=None)
ap.add_argument('--run2', default=None, help='second reference run overlaid in the figure (reads its reformed_cavity.json)')
ap.add_argument('--loop-runs', nargs='*', default=[], help='runs for the loop-gain-versus-spin panel')
ap.add_argument('--nphi', type=int, default=256, help='surface phases of the stored Boltzmann gain table G(M, phi0) (common-phase population counts)')
ap.add_argument('--nphi-stat', type=int, default=2048, help='surface phases behind the minimum, median and maximum gain at each mass (multiple of --nphi)')
ap.add_argument('--nphi-diag', type=int, default=16, help='surface phases of the perfect-wall diagnostics')
ap.add_argument('--nm', type=int, default=48); A = ap.parse_args(); O = A.run; assert A.nphi_stat % A.nphi == 0
d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq = d['sqrt_fin_over_fout']; I_in = d['incident_psi4_spectrum_rstar_m20']
S_E = d['echo_psi4_spectrum_equalE']; R_B0 = d['R_wall']
Mf, chif, rs_wall0, rs_p, TH = prm['M_f_Msun'], prm['chi_f'], prm['rstar_wall_M'], prm['rstar_ref_M'], prm['T_H_over_Minv']; mOm = float(wf[0] - kf[0])
a_in0 = Atr*I_in*np.exp(1j*kf*rs_p); W0 = R_B0*np.exp(-2j*kf*rs_wall0)*sq; j0 = np.argmin(np.abs(kf - 0.02)); scaleE = (S_E*(1 - R_in*W0)/(T*W0*a_in0))[j0].real
E_frac = P['E_RD_phys_Msun']/Mf; JE = prm['J_over_E_spectral']
def cspl(v): return (lambda x, a=CubicSpline(wf, v.real), b=CubicSpline(wf, v.imag): a(x) + 1j*b(x))
fT, fRs, fa, fsq = cspl(T), cspl(R_in*sq), cspl(a_in0), CubicSpline(wf, sq)
PS = ec.all_psds(HERE)
SRC = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); ZS = P.get('redshift', 0.0)     # absolute scale from the run's own source (detector-frame masses, its distance)
hp, hc = get_td_waveform(approximant='IMRPhenomT', mass1=SRC[0]*(1 + ZS), mass2=SRC[1]*(1 + ZS), spin1z=SRC[2], spin2z=SRC[3], distance=SRC[4], inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=P.get('f_lower', 20.0))
sc = float(np.abs(hp.numpy() - 1j*hc.numpy()).max())
def snr(H, ww, M, D, det): return ec.snr(H*(-2/ww**2), ww, M, D, *PS[det], 0.5 if det in ec.SPACE else 0.25, sc, Mf, D_ref=SRC[4])
def band(M, dw):
    """band grid |k| < 1.35 k_c(M) and the survivor numerator / loop on it"""
    br = ec.backreaction_net(prm, M, chif, E_frac, JE, 1.0); kc = br['kc']; k = np.arange(-1.35*kc, 1.35*kc, dw); w = mOm + k
    return dict(w=w, k=k, kc=kc, rsw=ec.wall_rstar(M, chif), S=ec.window(k, kc), T=fT(w), Rs=fRs(w), a=fa(w), sq=fsq(w))
def spectra(Bd, wall, phi0):
    k = Bd['k']; Rw = np.exp(-np.abs(k)/(2*TH)) if wall == 'Boltzmann' else np.ones_like(k)
    W = Rw*np.exp(1j*phi0)*np.exp(-2j*k*Bd['rsw']); loop = Bd['Rs']*W; Hs = Bd['T']*W*Bd['sq']*Bd['a']*scaleE*Bd['S']
    return Hs, loop
def flat_gain2(Hs, loop, w, N=None):
    f = (1 - loop**N)/(1 - loop) if N else 1/(1 - loop)
    return float(np.sum(np.abs(Hs*f)**2/w**4)/np.sum(np.abs(Hs)**2/w**4))
PHI = np.linspace(0, 2*np.pi, A.nphi, endpoint=False); MS = np.geomspace(2.0, 3e9, A.nm)
PHIS = np.linspace(0, 2*np.pi, A.nphi_stat, endpoint=False); PHID = np.linspace(0, 2*np.pi, A.nphi_diag, endpoint=False)   # fine grid for the statistics over phi0; coarse grid for the perfect-wall diagnostics
def gain_phases(M, phis, dw=5e-7):
    """Boltzmann re-formed gain rho_reformed/rho_survivor (PSD-flat weight) at mass M for all phases phis.  |1 - loop e^{i phi0}|^2 = 1 + |b|^2 - 2|b| cos(phi0 + arg b);
    dw = 5e-7 resolves the narrow lines next to the threshold at the highest template spin (checked against 1e-7)."""
    Bd = band(M, dw); k = Bd['k']; Rw = np.exp(-np.abs(k)/(2*TH)); b = Bd['Rs']*Rw*np.exp(-2j*k*Bd['rsw']); ab, arg = np.abs(b), np.angle(b)
    h2 = np.abs(Bd['T']*Rw*Bd['sq']*Bd['a']*scaleE*Bd['S'])**2/Bd['w']**4; h2 /= h2.sum(); c0 = 1 + ab**2; out_ = np.empty(len(phis))
    for j0_ in range(0, len(phis), 64): out_[j0_:j0_ + 64] = np.sqrt((h2[None, :]/(c0[None, :] - 2*ab[None, :]*np.cos(phis[j0_:j0_ + 64, None] + arg[None, :]))).sum(1))
    return out_
P_ = json.load(open(f'{O}/params.json')); POST = 'post_absorption_of' in P_; CHI = r"\chi'" if POST else r'\chi_f'; MLAB = r"M'" if POST else 'M_f'   # post-absorption runs: the cavity is that of the settled hole (chi', M')
out = dict(run=O, M_f=Mf, chi_f=chif, chi_pre=P_.get('chi_pre', chif), post_absorption=POST, phi0=PHI.tolist(), M_grid=MS.tolist(), n_phi_stat=A.nphi_stat, phi0_diag=PHID.tolist())
# ---- 1. Boltzmann re-formed gain G(M, phi0) = rho_reformed / rho_survivor (PSD-flat weight; the band is narrow, checked against detector SNRs below)
GS = np.array([gain_phases(M, PHIS) for M in MS]); G = GS[:, ::A.nphi_stat//A.nphi]      # (nm, nphi_stat) for the statistics; the stored table keeps every (nphi_stat/nphi)-th phase
out['gain_boltzmann'] = G.tolist(); out['gain_boltzmann_range'] = [float(GS.min()), float(GS.max())]
out['gain_boltzmann_stats'] = dict(min=GS.min(1).tolist(), median=np.median(GS, 1).tolist(), max=GS.max(1).tolist(), mean=GS.mean(1).tolist(), rms=np.sqrt((GS**2).mean(1)).tolist())   # over phi0 at each mass of M_grid
_jn = int(np.argmin(np.abs(np.log(MS/Mf)))); _gn = gain_phases(Mf, PHIS); out['gain_native_mass'] = dict(M=Mf, min=float(_gn.min()), median=float(np.median(_gn)), max=float(_gn.max()), median_16=float(np.median(_gn[::A.nphi_stat//16])), share_below_one=float(np.mean(_gn < 1)))
out['share_phi0_gain_below_one_all_masses'] = float(np.mean((GS < 1).all(0)))
print(f"Boltzmann re-formed gain rho_C/rho_B over M = 2..3e9 Msun and phi0: {GS.min():.2f} - {GS.max():.2f} (median {np.median(GS):.2f}); at the native mass median {out['gain_native_mass']['median']:.4f} ({A.nphi_stat} phases; 16 phases: {out['gain_native_mass']['median_16']:.4f})")
CASES = [('aLIGO O4', 67.0, 410.0), ('CE', 300.0, 410.0), ('ET-D', 1200.0, 410.0), ('LISA', 3e6, 3000.0), ('DECIGO', 1e5, 3000.0)]
chk = []
for det, M, D in CASES:
    Bd = band(M, 2e-6)
    for ph in (0.0, np.pi):
        Hs, lp = spectra(Bd, 'Boltzmann', ph); rB = snr(Hs, Bd['w'], M, D, det); rC = snr(Hs/(1 - lp), Bd['w'], M, D, det)
        chk.append(dict(det=det, M=M, phi0=ph, snr_survivor=rB, snr_reformed=rC, gain_det=rC/rB, gain_flat=float(np.sqrt(flat_gain2(Hs, lp, Bd['w'])))))
out['detector_check'] = chk
print('detector vs flat gain:', ', '.join(f"{c['det']} {c['M']:g} phi0={c['phi0']:.2f}: {c['gain_det']:.3f}/{c['gain_flat']:.3f}" for c in chk))
# ---- 1b. perfect re-formed gain after N round trips, G_P(M, phi0; N) on the same mass grid (band grid 1e-7 resolves N <= 1000)
for NN in (100, 1000):
    GP = np.zeros((A.nm, A.nphi_diag))
    for i, M in enumerate(MS):
        Bd = band(M, 1e-7)
        for j, ph in enumerate(PHID): Hs, lp = spectra(Bd, 'perfect', ph); GP[i, j] = np.sqrt(flat_gain2(Hs, lp, Bd['w'], NN))
    out[f'gain_perfect_N{NN}'] = GP.tolist(); print(f"perfect re-formed gain, N={NN}: {GP.min():.2f} - {GP.max():.2f} over M and phi0")
# ---- 1c. Boltzmann (N -> inf) vs perfect (N = 100) re-formed signals: noise-weighted match (max over time and phase), CE 300 Msun
def match(H1, H2, ww, M, det):
    MSUN_S = 4.925491025543576e-06; f = ww/(2*np.pi*M*MSUN_S); fp, Sp = PS[det]; Sn = np.interp(f, fp, Sp)
    h1 = H1*(-2/ww**2); h2 = H2*(-2/ww**2); z = np.fft.ifft(h1*np.conj(h2)/Sn, n=1 << int(np.ceil(np.log2(len(ww)*4))))
    return float(np.abs(z).max()*z.size/np.sqrt(np.sum(np.abs(h1)**2/Sn)*np.sum(np.abs(h2)**2/Sn)))
Bd = band(300.0, 1e-7); mt = []
for ph in PHID[::2]:
    HB, lB = spectra(Bd, 'Boltzmann', ph); HP, lP = spectra(Bd, 'perfect', ph)
    mt.append(dict(phi0=float(ph), match_single=match(HB, HP, Bd['w'], 300.0, 'CE'), match_reformed_N100=match(HB/(1 - lB), HP*(1 - lP**100)/(1 - lP), Bd['w'], 300.0, 'CE')))
out['match_BP'] = mt
print('B-P match (CE 300): single ' + f"{min(m['match_single'] for m in mt):.5f}-{max(m['match_single'] for m in mt):.5f}; re-formed (B N=inf vs P N=100) {min(m['match_reformed_N100'] for m in mt):.3f}-{max(m['match_reformed_N100'] for m in mt):.3f}")
# ---- 2. convergence with N (Boltzmann) and the perfect surface versus N
NS = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
conv = {}
for wall in ('Boltzmann', 'perfect'):
    Bd = band(Mf, 1e-7); rows = []
    for ph in (PHI[::A.nphi//64] if wall == 'Boltzmann' else PHID[::2]):      # Boltzmann: 64 phases; perfect wall: diagnostics
        Hs, lp = spectra(Bd, wall, ph); rows.append([np.sqrt(flat_gain2(Hs, lp, Bd['w'], N)) for N in NS])
    rows = np.array(rows); conv[wall] = dict(N=NS, gain_min=rows.min(0).tolist(), gain_max=rows.max(0).tolist(), gain_med=np.median(rows, 0).tolist())
    print(f"{wall:9s} rho_N/rho_survivor vs N (range over phi0): " + ', '.join(f"N={N}: {a:.2f}-{b:.2f}" for N, a, b in zip(NS, rows.min(0), rows.max(0))))
    if wall == 'perfect':
        k = Bd['k']; Rw = np.ones_like(k); loopP = Bd['Rs']*np.exp(-2j*k*Bd['rsw']); g = np.abs(loopP); tau_rt = 2*abs(Bd['rsw'])
        conv[wall]['max_gain_in_band'] = float(g.max()); conv[wall]['efold_rt'] = float(1/np.log(g.max()))
        conv[wall]['tau_rt_M'] = tau_rt
        print(f"   perfect: max in-band |loop| = {g.max():.6f} -> instability e-fold after {1/np.log(g.max()):.0f} round trips ({tau_rt/np.log(g.max()):.3g} M)")
out['vs_N'] = conv
# perfect vs Boltzmann after N round trips, detector SNRs (phi0 range), CE 300 / DECIGO 1e5
pv = []
for det, M, D in CASES[1:2] + CASES[4:5]:
    Bd = band(M, 1e-7)
    for N in (1, 10, 100, 1000):
        vals = []
        for ph in PHID[::4]:
            HB, lB = spectra(Bd, 'Boltzmann', ph); HP, lP = spectra(Bd, 'perfect', ph)
            vals.append((snr(HB*(1 - lB**N)/(1 - lB), Bd['w'], M, D, det), snr(HP*(1 - lP**N)/(1 - lP), Bd['w'], M, D, det)))
        vals = np.array(vals); pv.append(dict(det=det, M=M, N=N, snrB=[float(vals[:, 0].min()), float(vals[:, 0].max())], snrP=[float(vals[:, 1].min()), float(vals[:, 1].max())]))
        print(f"   {det} {M:g}: N={N:5d}  Boltzmann {vals[:,0].min():.3g}-{vals[:,0].max():.3g}   perfect {vals[:,1].min():.3g}-{vals[:,1].max():.3g}")
out['perfect_vs_boltzmann_N'] = pv
json.dump(out, open(f'{O}/reformed_cavity.json', 'w'), indent=1)
# ---- 3. figure (Boltzmann surface only; the perfect-wall numbers above are internal diagnostics)
if A.figdir:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False})
    fig, ax = plt.subplots(1, 4, figsize=(13.6, 2.9)); fig.subplots_adjust(wspace=0.42)
    Bd = band(Mf, 2e-6); kk = Bd['k']/Bd['kc']
    w_full = mOm + np.arange(-3*Bd['kc'], 3*Bd['kc'], 2e-6); kfull = w_full - mOm
    Rw = np.exp(-np.abs(kfull)/(2*TH)); Wf = Rw*np.exp(-2j*kfull*Bd['rsw']); Hfull = fT(w_full)*Wf*fsq(w_full)*fa(w_full)*scaleE/(1 - fRs(w_full)*Wf)
    Hs, lp = spectra(Bd, 'Boltzmann', 0.0); nrm = np.abs(Hs).max()
    ax[0].semilogy(kfull/Bd['kc'], np.abs(Hfull)/nrm, color='0.6', lw=0.8, label='full echo train, no filter')
    ax[0].semilogy(kk, np.abs(Hs)/nrm, color='k', lw=1.2, label='survivor (single reflection)')
    ax[0].semilogy(kk, np.abs(Hs/(1 - lp))/nrm, color='C0', lw=1.0, label=r're-formed Boltzmann surface ($\phi_0=0$)')
    ax[0].set_xlim(-3, 3); ax[0].set_ylim(1e-2, 3e2); ax[0].set_xlabel(r'$k/k_c$'); ax[0].set_ylabel(r'$|\tilde h|$ / survivor peak'); ax[0].legend(loc='upper left', fontsize=5.8)
    ax[0].axvspan(-1.3, 1.3, color='C2', alpha=0.12, lw=0); ax[0].set_title(rf'${CHI}={chif:.2f}$, ${MLAB}={Mf:.0f}\,M_\odot$', loc='left', fontsize=7)
    R2 = json.load(open(f'{A.run2}/reformed_cavity.json')) if A.run2 and os.path.exists(f'{A.run2}/reformed_cavity.json') else None
    sets = [(conv['Boltzmann'], MS, G, 'C0', rf'${CHI}={chif:.2f}$ (GW150914-like)')]
    if R2 is not None: sets.append((R2['vs_N']['Boltzmann'], np.array(R2['M_grid']), np.array(R2['gain_boltzmann']), 'C3', rf"${CHI}={R2['chi_f']:.2f}$ (GW231123-like)"))
    for c, Mg_, G_, col, lab in sets:
        ax[1].fill_between(c['N'], c['gain_min'], c['gain_max'], color=col, alpha=0.2, lw=0); ax[1].semilogx(c['N'], c['gain_med'], color=col, lw=1.2, label=lab)
        ax[2].fill_between(Mg_, G_.min(1), G_.max(1), color=col, alpha=0.15, lw=0); ax[2].semilogx(Mg_, np.median(G_, 1), color=col, lw=1.2, label=lab + r', median $\phi_0$')
    ax[1].set_xlabel('round trips $N$ after the first reflection'); ax[1].set_ylabel(r'$\rho_N/\rho_{\rm survivor}$ (Boltzmann)'); ax[1].legend(fontsize=5.8, loc='lower right'); ax[1].set_ylim(0.9, 4.0)
    for ph, ls, lab in ((0.0, '-', '0'), (np.pi, ':', r'\pi')):
        jj = int(round(ph/(2*np.pi)*A.nphi)) % A.nphi; ax[2].semilogx(MS, G[:, jj], color='C0', ls=ls, lw=0.7, label=rf'$\phi_0={lab}$')
    ax[2].set_xlabel(r'detector-frame $M_f$ [$M_\odot$]'); ax[2].set_ylabel(r'$\rho_{\rm re\text{-}formed}/\rho_{\rm survivor}$'); ax[2].legend(fontsize=5.6, loc='upper right'); ax[2].set_ylim(1, 4.5)
    # (d) ergoregion stability of the Boltzmann surface: |R_BH(k)| e^{-|k|/2T_H} < 1 for all superradiant k  <=>  s(k) = 2 T_H ln|R_BH(k)|/|k| < 1;
    #     |R_BH| from flux conservation |R_BH|^2 = 1 - Gamma (open symbols: barrier reflection coefficient as computed)
    LG = []
    for r_ in A.loop_runs:
        try: dd = np.load(f'{r_}/echo_spectra.npz'); pp = json.load(open(f'{r_}/params_for_backreaction.json'))
        except FileNotFoundError: continue
        kq = dd['k']; sup = kq < -2e-4; b_ = np.abs(kq) < 0.02; Rb_ = np.abs(dd['R_in_SN']*dd['sqrt_fin_over_fout']); Rf_ = np.sqrt(np.clip(1 - dd['Gamma'], 0, None)); th = pp['T_H_over_Minv']
        LG.append(dict(run=os.path.basename(r_.rstrip('/')), chi_f=pp['chi_f'], chi_pre=json.load(open(f'{r_}/params.json')).get('chi_pre', pp['chi_f']), T_H=th, s_flux=float(np.nanmax(2*th*np.log(Rf_[sup])/np.abs(kq[sup]))), s_raw=float(np.nanmax(2*th*np.log(Rb_[sup])/np.abs(kq[sup]))),
                       loop_max_flux=float(np.nanmax((Rf_*dd['R_wall'])[sup])), flux_residual_band=float(np.nanmax(np.abs(1 - Rb_**2 - dd['Gamma'])[b_])),
                       max_amplification=float(np.nanmax(Rf_[sup]**2) - 1), k_min=float(kq[0])))
    if LG:
        LG.sort(key=lambda x: x['chi_f']); xc = [x['chi_f'] for x in LG]
        ax[3].semilogy(xc, [x['s_flux'] for x in LG], 'o-', color='C0', ms=3.5, lw=1.1, label=r'stability index $s$, $|\mathcal{R}_{\rm BH}|^2=1-\Gamma$')
        ax[3].semilogy(xc, [x['s_raw'] for x in LG], 'o', mfc='none', color='C3', ms=4.5, mew=0.7, label=r'$s$ with the computed $|\mathcal{R}_{\rm BH}|$')
        ax[3].semilogy(xc, [x['max_amplification'] for x in LG], 's--', color='C1', ms=3, lw=0.8, label=r'max superradiant gain $|\mathcal{R}_{\rm BH}|^2-1$')
        ax[3].axhline(1, color='k', lw=0.8, ls=':'); ax[3].text(0.42, 1.25, 'ergoregion instability', fontsize=5.8)
        ax[3].set_ylim(1e-5, 5); ax[3].set_xlabel(r"spin of the hole carrying the cavity ($\chi'$ after absorption)" if POST else r'remnant spin $\chi_f$'); ax[3].set_ylabel('stability index / amplification'); ax[3].legend(fontsize=5.3, loc='lower right')
        out['loop_gain_vs_spin'] = LG; json.dump(out, open(f'{O}/reformed_cavity.json', 'w'), indent=1)
    for a_, l in zip(ax, 'abcd'): a_.text(-0.2, 1.04, l, transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(f'{A.figdir}/fig_reformed_cavity.png', dpi=220, bbox_inches='tight'); print('->', f'{A.figdir}/fig_reformed_cavity.png')
