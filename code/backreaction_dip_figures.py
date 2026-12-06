#!/usr/bin/env python
"""
backreaction_dip_figures.py -- main-text figures and numbers of the backreaction paper (v5), computed from the stored outputs of
kerr_echo_pipeline.py (echo_spectra.npz, params*.json, stage 7 backreaction/, reformed_cavity.json) for the GW150914-like run (--out)
and, optionally, the GW231123-like run (--out2). Only the Boltzmann surface is shown (a perfect wall is ergoregion-unstable).

  fig1_walls_and_escape.png   Boltzmann reflectivity, greybody factor, incident packet spectrum and escape band (both events);
                              first reflection and filtered survivor
  fig2_survivor_dip.png       linear zero of the horizon-to-infinity transmission; two-lobe survivor spectra and envelopes (both events),
                              compared with the analytic 'derivative of a raised-cosine packet' prediction (mid-echo node)
  fig3_survivor_detectability.png  characteristic strain of the re-formed Boltzmann surface vs noise; SNR vs mass for both reference spins
  dip_numbers.json            node time, hump separation, dip depth, lobe energies and the analytic prediction (GW150914-like run;
                              the perfect-wall entries are kept only as an internal diagnostic and are not used in the paper)
  dip_numbers_event2.json     the same quantities for the --out2 run

Usage (from code/):  python backreaction_dip_figures.py --out ../runs/V0 --out2 ../runs/GW231123 --figdir ../paper/figures
"""
import os, json, csv, argparse, warnings
import numpy as np
from scipy.interpolate import CubicSpline
warnings.filterwarnings('ignore')
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
from scipy.optimize import brentq, minimize_scalar
from pycbc.waveform import get_td_waveform
import pycbc.psd as ppsd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='../precomputed_out'); ap.add_argument('--figdir', default='../paper/figures'); ap.add_argument('--out2', default=None, help='second reference event (e.g. ../runs/GW231123)'); A = ap.parse_known_args()[0]
O = A.out; FIG = A.figdir; os.makedirs(FIG, exist_ok=True)
MSUN_S = 4.925491025543576e-06; Msun = 1.98847e30; Mpc = 3.0856775814913674e22
G_SI, c_SI, hbar = 6.6743e-11, 2.99792458e8, 1.054571817e-34; M_Pl = np.sqrt(hbar*c_SI/G_SI)
trapz = np.trapezoid      # NumPy >= 2.0 (np.trapz was removed in later releases)

d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq_fio = d['sqrt_fin_over_fout']
R_B = d['R_wall']; I_in = d['incident_psi4_spectrum_rstar_m20']; S_E = d['echo_psi4_spectrum_equalE']; Gam = d['Gamma']; u = d['u']
Mf, chif, rp, OmH, T_H, rs_wall0, rs_p = prm['M_f_Msun'], prm['chi_f'], prm['r_plus'], prm['Omega_H'], prm['T_H_over_Minv'], prm['rstar_wall_M'], prm['rstar_ref_M']
APPROX = prm.get('approximant', 'SEOBNRv4')
M, a, m = 1.0, chif, 2; rm = M - np.sqrt(M**2 - a**2); dwf = wf[1] - wf[0]; Mf_s = Mf*MSUN_S; mOm = m*OmH
a_in0 = Atr*I_in*np.exp(1j*kf*rs_p); W0 = R_B*np.exp(-2j*kf*rs_wall0)*sq_fio; j0 = np.argmin(np.abs(wf - 0.5))
scaleE = (S_E*(1 - R_in*W0)/(T*W0*a_in0))[j0].real
w_lo, w_hi = wf[0], wf[-1]; taper = np.ones_like(wf); e1 = wf < w_lo + 0.03; e2 = wf > w_hi - 0.05          # edge tapers of the stored window (V0: 0.28 / 0.70)
taper[e1] = 0.5 - 0.5*np.cos(np.pi*(wf[e1] - w_lo)/0.03); taper[e2] = 0.5 + 0.5*np.cos(np.pi*(wf[e2] - (w_hi - 0.05))/0.05)
WALLS = {'Boltzmann': R_B, 'perfect': np.ones_like(wf)}
def wall_rstar(M_msun): return -0.5*4*(1 + 1/np.sqrt(1 - chif**2))*np.log(M_msun*Msun/M_Pl)
def rstar_of_r(rv): return rv + 2*M*rp/(rp - rm)*np.log((rv - rp)/(2*M)) - 2*M*rm/(rp - rm)*np.log((rv - rm)/(2*M))
E_RD_frac = P['E_RD_phys_Msun']/Mf; wbar = np.sum(wf*np.abs(I_in)**2)/np.sum(np.abs(I_in)**2)
import sys; sys.path.insert(0, HERE); import echo_common as ec
J_over_E = prm.get('J_over_E_spectral', m/wbar)                    # spectral angular-momentum flux int (m/w) dE_H / int dE_H
WINDOW = os.environ.get('ECHO_WINDOW', 'raised-cosine')                # escape-window shape (robustness tests; default of the paper)
def backreaction(M_msun, eps_E=1.0): return ec.backreaction_net(prm, M_msun, chif, E_RD_frac, J_over_E, eps_E)
def S_win(k, kc, lo=0.7, hi=1.3): return ec.window(k, kc, WINDOW).real if WINDOW == 'raised-cosine' else ec.window(k, kc, WINDOW)
def first_spec(Rw, M_msun): W = Rw*np.exp(-2j*kf*wall_rstar(M_msun))*sq_fio; return T*W*a_in0*scaleE*taper
def survivor_spec(Rw, M_msun): br = backreaction(M_msun); return first_spec(Rw, M_msun)*S_win(kf, br['kc']), br
def to_time(Sw, uu):
    out = np.zeros(len(uu), complex); kern = -2.0/wf**2
    for i0 in range(0, len(uu), 2000):
        us = uu[i0:i0+2000]; out[i0:i0+2000] = (np.exp(-1j*np.outer(us, wf)) @ (Sw*kern))*dwf/(2*np.pi)
    return out

# ---------------------------------------------------------------- survivor for both walls (GW150914-like remnant) and the analytic node prediction
br = backreaction(Mf); kc = br['kc']; u_echo = -2*br['rs_wall']                       # geometric first-echo time
uu = np.arange(u_echo - 3000, u_echo + 3000, 1.0)
surv = {nm: survivor_spec(Rw, Mf)[0] for nm, Rw in WALLS.items()}; hsurv = {nm: to_time(Sw, uu) for nm, Sw in surv.items()}
first = {nm: first_spec(Rw, Mf) for nm, Rw in WALLS.items()}
# analytic model: h(u) = C e^{-i m Omega_H u} i d/du s(u - u_e), s = inverse FT of the raised-cosine escape window S(k) (real, even)
def s_rc(x, beta=0.3):                     # x = k_c u ; FT of S(k) with flat |k|<0.7 k_c, cosine roll-off to 1.3 k_c (raised-cosine impulse response)
    x = np.asarray(x, float); xs = np.where(np.abs(x) < 1e-9, 1e-9, x)
    den = 1 - (2*beta*xs/np.pi)**2; den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    return np.sin(xs)/xs*np.cos(beta*xs)/den
xg = np.linspace(-40, 40, 160001); ds = np.gradient(s_rc(xg), xg)
x_hump = xg[xg > 0][np.argmax(np.abs(ds[xg > 0][:20000]))]                          # first extremum of s' (main hump), on the grid (step 5e-4)
from scipy.optimize import brentq as _bq
x_hump = float(_bq(lambda x_, h_=1e-4: float((s_rc(x_ + h_) - 2*s_rc(x_) + s_rc(x_ - h_))/h_**2), x_hump - 5e-3, x_hump + 5e-3, xtol=1e-12))   # refined: zero of s'' (1.98742; the grid value was 1.9875)
pred_sep_M = 2*x_hump/kc
def env_stats(h):
    e = np.abs(h); jc = np.argmin(np.abs(uu - u_echo)); win = np.abs(uu - u_echo) < 0.9*pred_sep_M
    jl = np.argmax(np.where(win & (uu < u_echo), e, 0)); jr = np.argmax(np.where(win & (uu > u_echo), e, 0))
    jm = jl + np.argmin(e[jl:jr+1])
    return dict(node_time_minus_echo_M=float(uu[jm] - u_echo), node_time_s=float(uu[jm]*Mf_s), hump_sep_M=float(uu[jr] - uu[jl]), hump_sep_s=float((uu[jr] - uu[jl])*Mf_s),
                dip_depth=float(e[jm]/min(e[jl], e[jr])), hump_ratio=float(e[jl]/e[jr]), peak=float(e.max()))
def lobe_split(Sw):
    E = np.abs(Sw)**2/wf**2; lo = np.sum(E[kf < 0]); hi = np.sum(E[kf > 0]); return float(lo/(lo + hi)), float(hi/(lo + hi))
stats = {nm: dict(**env_stats(hsurv[nm]), lobe_energy_below_above=lobe_split(surv[nm])) for nm in WALLS}
# analytic envelope, normalised to the numerical Boltzmann hump height
env_pred = np.abs(np.gradient(s_rc(kc*(uu - u_echo)), uu)); env_pred *= stats['Boltzmann']['peak']/env_pred.max()
corr = {nm: float(np.corrcoef(np.abs(hsurv[nm]), env_pred)[0, 1]) for nm in WALLS}
# transmission near threshold
sel_k = np.abs(kf) < 0.03; Tk = T[sel_k]; kk = kf[sel_k]
tau1 = np.polyfit(kk[np.abs(kk) < 0.004], Tk[np.abs(kk) < 0.004], 1)[0]
inband = np.abs(kf) < 1.3*kc
num = dict(approximant=APPROX, k_c=float(kc), L_star=float(br['Lstar']), f_c_Hz=float(kc/(2*np.pi*Mf_s)), f_H_Hz=float(mOm/(2*np.pi*Mf_s)), u_echo_M=float(u_echo), u_echo_s=float(u_echo*Mf_s),
           analytic_hump_sep_M=float(pred_sep_M), analytic_hump_sep_s=float(pred_sep_M*Mf_s), analytic_x_hump=float(x_hump), survivor=stats, envelope_corr_with_analytic=corr,
           RB_min_in_escape_band=float(R_B[inband].min()), RB_at_08kc=float(np.exp(-0.8*kc/(2*T_H))), tau1_abs=float(abs(tau1)),
           survivor_peak_ratio_P_over_B=float(stats['perfect']['peak']/stats['Boltzmann']['peak']),
           first_peak_ratio_P_over_B=float(np.abs(to_time(first['perfect'], uu)).max()/np.abs(to_time(first['Boltzmann'], uu)).max()))
json.dump(num, open(f'{FIG}/dip_numbers.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in num.items() if k != 'survivor'}, indent=0)); print(json.dumps(stats, indent=0))

# ---------------------------------------------------------------- second reference event (GW231123-like): same quantities, Boltzmann surface
def load_event(O2):
    d2 = np.load(f'{O2}/echo_spectra.npz'); p2 = json.load(open(f'{O2}/params_for_backreaction.json')); P2 = json.load(open(f'{O2}/params.json'))
    e = dict(wf=d2['omega'], kf=d2['k'], T=d2['T_SN_to_psi4inf'], Gam=d2['Gamma'], RB=d2['R_wall'], I=d2['incident_psi4_spectrum_rstar_m20'], Mf=p2['M_f_Msun'], chif=p2['chi_f'],
             TH=p2['T_H_over_Minv'], rs0=p2['rstar_wall_M'], z=P2.get('redshift', 0.0), src=P2.get('source'), prm=p2, P=P2)
    W0 = e['RB']*np.exp(-2j*e['kf']*e['rs0'])*d2['sqrt_fin_over_fout']
    e['first'] = d2['echo_psi4_spectrum_equalE']*(1 - d2['R_in_SN']*W0)                 # first reflection (Boltzmann), wall at its own r*_wall
    e['Rs'] = d2['R_in_SN']*d2['sqrt_fin_over_fout']; e['N1'] = e['first']*np.exp(2j*e['kf']*e['rs0'])
    Msrc = e['Mf']/(1 + e['z']); e['br'] = ec.backreaction_net(p2, e['Mf'], e['chif'], P2['E_RD_phys_Msun']/e['Mf'], p2['J_over_E_spectral'], 1.0, M_wall_msun=ec.wall_mass(e['Mf'], e['z']))   # Msrc: source-frame mass (reported); surface logarithm: echo_common.wall_mass
    e['kc'] = e['br']['kc']; e['surv'] = e['first']*ec.window(e['kf'], e['kc']).real; e['Mf_s'] = e['Mf']*MSUN_S; e['u_echo'] = -2*e['rs0']; e['mOm'] = float(e['wf'][0] - e['kf'][0])
    dw2 = e['wf'][1] - e['wf'][0]
    def tt(Sw, uu_):
        out = np.zeros(len(uu_), complex); kern = -2.0/e['wf']**2
        for i0 in range(0, len(uu_), 2000):
            us = uu_[i0:i0+2000]; out[i0:i0+2000] = (np.exp(-1j*np.outer(us, e['wf'])) @ (Sw*kern))*dw2/(2*np.pi)
        return out
    e['uu'] = np.arange(e['u_echo'] - 3.5/e['kc']*np.pi, e['u_echo'] + 3.5/e['kc']*np.pi, 1.0); e['hsurv'] = tt(e['surv'], e['uu'])
    eh = np.abs(e['hsurv']); win = np.abs(e['uu'] - e['u_echo']) < 0.9*2*x_hump/e['kc']
    jl = np.argmax(np.where(win & (e['uu'] < e['u_echo']), eh, 0)); jr = np.argmax(np.where(win & (e['uu'] > e['u_echo']), eh, 0)); jm = jl + np.argmin(eh[jl:jr+1])
    e['stats'] = dict(node_time_minus_echo_M=float(e['uu'][jm] - e['u_echo']), hump_sep_M=float(e['uu'][jr] - e['uu'][jl]), hump_sep_s=float((e['uu'][jr] - e['uu'][jl])*e['Mf_s']),
                      dip_depth=float(eh[jm]/min(eh[jl], eh[jr])), hump_ratio=float(eh[jl]/eh[jr]), peak=float(eh.max()))
    sk2 = np.abs(e['kf']) < 0.03; e['kk'] = e['kf'][sk2]; e['Tk'] = e['T'][sk2]
    inb = np.abs(e['kf']) < 1.3*e['kc']
    e['num'] = dict(M_f_det=e['Mf'], M_f_src=Msrc, z=e['z'], chi_f=e['chif'], k_c=float(e['kc']), L_star=float(e['br']['Lstar']), f_c_Hz=float(e['kc']/(2*np.pi*e['Mf_s'])),
                    f_H_Hz=float(e['mOm']/(2*np.pi*e['Mf_s'])), u_echo_M=float(e['u_echo']), u_echo_s=float(e['u_echo']*e['Mf_s']), analytic_hump_sep_M=float(2*x_hump/e['kc']),
                    analytic_hump_sep_s=float(2*x_hump/e['kc']*e['Mf_s']), RB_min_in_escape_band=float(e['RB'][inb].min()), RB_at_08kc=float(np.exp(-0.8*e['kc']/(2*e['TH']))),
                    survivor=e['stats'], E_net_over_gross=p2.get('E_net_over_gross', 1.0), chi_after=float(e['br']['chi_new']), mOmH_after=float(e['br']['mOmH_new']),
                    threshold_shift_over_kc=float((e['br']['mOmH_new'] - e['br']['mOmH'])/e['kc']), w220=P2['w220'], J_over_E=p2['J_over_E_spectral'], A_over_E=p2['A_over_E'],
                    peak_first_reflection=float(np.abs(tt(e['first'], e['uu'])).max()))
    return e
EV2 = load_event(A.out2) if A.out2 else None
if EV2 is not None:
    json.dump(EV2['num'], open(f'{FIG}/dip_numbers_event2.json', 'w'), indent=1); print('event 2:', json.dumps(EV2['num'], indent=0))

# ---------------------------------------------------------------- plotting style (consistent with the other figures)
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
def letter(ax, l): ax.text(-0.14, 1.07, l, transform=ax.transAxes, fontweight='bold', fontsize=10)
C1E, C2E = 'C3', 'C0'          # GW150914-like (red), GW231123-like (blue)
CHI = r"\chi'" if 'post_absorption_of' in P else r'\chi_f'   # post-absorption evaluation: the spectra belong to the settled hole (chi')
L1 = f'GW150914-like (${CHI}={chif:.2f}$)'; L2 = (f'GW231123-like (${CHI}={EV2["chif"]:.2f}$)' if EV2 is not None else '')

# ---------------------------------------------------------------- Fig 1: Boltzmann surface, escape band, first reflection (both events)
bc = list(csv.DictReader(open(f'{O}/backreaction/backreaction_escape_vs_mass.csv')))
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.8)); fig.subplots_adjust(wspace=0.30)
ax = axs[0]; PKA = []
for ev, col, lab in (((wf, kf, R_B, Gam, I_in, kc, mOm), C1E, L1),) + ((((EV2['wf'], EV2['kf'], EV2['RB'], EV2['Gam'], EV2['I'], EV2['kc'], EV2['mOm']), C2E, L2),) if EV2 is not None else ()):
    w_, k_, RB_, G_, I_, kc_, mOm_ = ev; dE = np.abs(I_)**2; dE = dE/dE.max()
    ax.fill_between(w_, 0, dE, color=col, alpha=0.12, lw=0); ax.plot(w_, dE, color=col, lw=0.8, ls=':', alpha=0.9)
    ax.plot(w_, RB_**2, color=col, lw=1.4, label=f'$|\\mathcal{{R}}_{{\\rm wall}}|^2$, {lab}'); ax.plot(w_, G_, color=col, lw=0.9, ls='--')
    ax.axvspan(mOm_ - 1.3*kc_, mOm_ + 1.3*kc_, color='C2', alpha=0.45, lw=0)
    ip = int(np.argmax(dE)); PKA.append((w_[ip], col, lab.split(' (')[0]))       # direct label of each packet spectrum at its peak
for (wp_, col, nm), dy in zip(PKA, (0.07, 0.19)):
    ax.annotate(f'{nm} packet', (wp_, 1.0), xytext=(wp_ + 0.012, 1.0 + dy), fontsize=5.8, color=col, ha='left', va='bottom', arrowprops=dict(arrowstyle='-', color=col, lw=0.6))
ax.plot([], [], color='0.3', lw=0.9, ls='--', label='greybody factor $\\Gamma$ (colour = source)')
ax.fill_between([], [], color=C1E, alpha=0.2, ls=':', lw=0.8, edgecolor=C1E, label='incident packet spectrum (norm.), GW150914-like')
if EV2 is not None: ax.fill_between([], [], color=C2E, alpha=0.2, ls=':', lw=0.8, edgecolor=C2E, label='incident packet spectrum (norm.), GW231123-like')
ax.fill_between([], [], color='C2', alpha=0.45, label='escape band $|k|<1.3k_c$')
ax.set_xlim(0.3, 0.75); ax.set_ylim(-0.05, 1.85); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xlabel('$M_f\\omega$'); ax.set_ylabel('energy coefficient'); ax.legend(loc='upper left', ncol=1, fontsize=6, handlelength=1.5)
ax.set_title('Boltzmann reflectivity peaks at the superradiant threshold', loc='left'); letter(ax, 'a')
ax = axs[1]; sk = np.abs(kf) < 0.06
ax.semilogy(kf[sk]/kc, np.abs(first['Boltzmann'][sk])/wf[sk]**2, color=C1E, lw=0.9, alpha=0.6, label=f'first reflection, {L1}')
ax.semilogy(kf[sk]/kc, np.abs(surv['Boltzmann'][sk])/wf[sk]**2, color=C1E, lw=1.6, label='survivor of the effective horizon backreaction')
if EV2 is not None:
    sk2 = np.abs(EV2['kf']) < 6*EV2['kc']
    ax.semilogy(EV2['kf'][sk2]/EV2['kc'], np.abs(EV2['first'][sk2])/EV2['wf'][sk2]**2, color=C2E, lw=0.9, alpha=0.6, label=f'first reflection, {L2}')
    ax.semilogy(EV2['kf'][sk2]/EV2['kc'], np.abs(EV2['surv'][sk2])/EV2['wf'][sk2]**2, color=C2E, lw=1.6, label='survivor of the effective horizon backreaction')
ax.axvspan(-1.3, 1.3, color='C2', alpha=0.2, lw=0); ax.set_xlim(-6, 6)
ymax = max(np.abs(first['Boltzmann'][sk]/wf[sk]**2).max(), np.abs(EV2['first'][sk2]/EV2['wf'][sk2]**2).max() if EV2 is not None else 0)
ax.set_ylim(np.abs(surv['Boltzmann']/wf**2).max()*1e-3, ymax*3)
ax.set_xlabel('$(\\omega-m\\Omega_H)/k_c$'); ax.set_ylabel('$|\\tilde h|$ (units of merger peak $\\times M_f$)'); ax.legend(loc='lower right', fontsize=5.8)
ax.set_title('The backreaction filter keeps the band around the threshold', loc='left'); letter(ax, 'b')
fig.savefig(f'{FIG}/fig1_walls_and_escape.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# ---------------------------------------------------------------- Fig 2: the dip (both events)
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8)); fig.subplots_adjust(wspace=0.55)
ax = axs[0]; ax.plot(kk, np.abs(Tk), color=C1E, lw=1.3, label=f'$|\\mathcal{{T}}|$, {L1}'); ax.plot(kk, np.abs(tau1)*np.abs(kk), color=C1E, ls=':', lw=0.9)
ax2 = ax.twinx(); ph = np.unwrap(np.angle(Tk)); ax2.plot(kk, ph - ph[np.argmin(np.abs(kk + 0.02))], color=C1E, lw=0.8, alpha=0.5)
if EV2 is not None:
    t2 = np.polyfit(EV2['kk'][np.abs(EV2['kk']) < 0.004], EV2['Tk'][np.abs(EV2['kk']) < 0.004], 1)[0]; EV2['num']['tau1_abs'] = float(abs(t2))
    ax.plot(EV2['kk'], np.abs(EV2['Tk']), color=C2E, lw=1.3, label=f'$|\\mathcal{{T}}|$, {L2}'); ax.plot(EV2['kk'], abs(t2)*np.abs(EV2['kk']), color=C2E, ls=':', lw=0.9)
    ph2 = np.unwrap(np.angle(EV2['Tk'])); ax2.plot(EV2['kk'], ph2 - ph2[np.argmin(np.abs(EV2['kk'] + 0.02))], color=C2E, lw=0.8, alpha=0.5)
    json.dump(EV2['num'], open(f'{FIG}/dip_numbers_event2.json', 'w'), indent=1)
ax.plot([], [], color='0.4', ls=':', lw=0.9, label='$\\tau_1|k|$'); ax.plot([], [], color='0.4', lw=0.8, alpha=0.5, label='arg $\\mathcal{T}$ (right axis)')
ax.set_xlabel('$k=\\omega-m\\Omega_H$ [$1/M_f$]'); ax.set_ylabel('$|\\mathcal{T}|$'); ax2.set_ylabel('arg $\\mathcal{T}$ (rel.) [rad]'); ax2.spines['right'].set_visible(True)
ax.legend(loc='upper center', fontsize=6); ax.set_title('Transmission: simple zero, $\\pi$ phase jump at $k=0$', loc='left'); letter(ax, 'a')
ax = axs[1]; y = np.abs(surv['Boltzmann'])/wf**2; ax.plot(kf/kc, y/y.max(), color=C1E, lw=1.4, label=L1)
if EV2 is not None: y2 = np.abs(EV2['surv'])/EV2['wf']**2; ax.plot(EV2['kf']/EV2['kc'], y2/y2.max(), color=C2E, lw=1.4, ls='--', label=L2)
xx = np.linspace(-1.5, 1.5, 601); model = np.abs(xx)*S_win(xx*kc, kc); ax.plot(xx, model/model.max(), color='k', lw=0.8, ls=':', label='$|k|\\,S(k)$ (model)')
ax.set_xlim(-1.6, 1.6); ax.set_xlabel('$(\\omega-m\\Omega_H)/k_c$'); ax.set_ylabel('survivor $|\\tilde h|$ (normalised)'); ax.legend(loc='upper center', fontsize=6)
ax.set_title('Survivor spectrum: two lobes around the zero', loc='left'); letter(ax, 'b')
ax = axs[2]; mag = 1.0/stats['Boltzmann']['peak']; xs_ = (uu - u_echo)*kc
ax.plot(xs_, hsurv['Boltzmann'].real*mag, color=C1E, lw=0.3, alpha=0.4); ax.plot(xs_, np.abs(hsurv['Boltzmann'])*mag, color=C1E, lw=1.4, label=f'$|h|$, {L1}')
if EV2 is not None: ax.plot((EV2['uu'] - EV2['u_echo'])*EV2['kc'], np.abs(EV2['hsurv'])/EV2['stats']['peak'], color=C2E, lw=1.2, ls='--', label=f'$|h|$, {L2}')
ax.plot(xs_, env_pred*mag, color='k', lw=0.9, ls=':', label='analytic $|ds/du|$'); ax.axvline(0, color='0.6', lw=0.6)
ax.set_xlim(-12, 12); ax.set_ylim(-1.15, 1.35); ax.set_xlabel('$(u-u_e)\\,k_c$'); ax.set_ylabel('$h/|h_{\\rm surv}|_{\\rm max}$'); ax.legend(loc='upper right', ncol=1, fontsize=6)
ax.set_title('Zero-phase backreaction filter: central dip at the echo time', loc='left'); letter(ax, 'c')
fig.savefig(f'{FIG}/fig2_survivor_dip.png', dpi=200, bbox_inches='tight'); plt.close(fig)

if not os.path.exists(f'{O}/reformed_cavity.json'):
    print('no reformed_cavity.json in', O, '-> Fig 3 skipped (numbers only)')
else:
    # ---------------------------------------------------------------- Fig 3: detectability of the re-formed Boltzmann surface, both reference spins
    pdet = list(csv.DictReader(open(f'{O}/backreaction/backreaction_detectability.csv'))); DETN = []
    for r in pdet:
        if r['detector'] not in DETN: DETN.append(r['detector'])
    cols = {'aLIGO O4': 'k', 'aLIGO design': 'C0', 'A+': 'C9', 'Adv. Virgo': 'C7', 'KAGRA': 'C8', 'ET-D': 'C2', 'CE': 'C1', 'LISA': 'C4', 'Taiji': 'teal', 'TianQin': 'C6', 'DECIGO': 'C5'}
    lisa_psd = ec.lisa_psd                                   # shared implementation (echo_common), finite on the whole grid
    def tianqin_psd(f):
        L = np.sqrt(3)*1e8; fstar = c_SI/(2*np.pi*L); return 10/(3*L**2)*(1e-24 + 4e-30/(2*np.pi*f)**4*(1 + 1e-4/f))*(1 + (f/(0.41*fstar))**2)
    def decigo_psd(f): fp = 7.36; return 2.5*(7.05e-48*(1 + (f/fp)**2) + 4.8e-51*f**(-4)/(1 + (f/fp)**2) + 5.33e-52*f**(-4))
    def ground_psd(name, flow, fhigh=4096.0, df=0.1):
        if name.endswith('.txt'):
            dd = np.loadtxt(os.path.join(HERE, name)); f = np.arange(flow, min(fhigh, dd[-1, 0]), df); return f, np.interp(f, dd[:, 0], dd[:, 1])**2
        n = int(fhigh/df) + 1; p = getattr(ppsd, name)(n, df, flow); f = p.sample_frequencies.numpy(); S = p.numpy(); ok = (S > 0) & (f >= flow); return f[ok], S[ok]
    GD = {'aLIGO O4': ('aLIGO_O4_high_asd.txt', 10.3), 'aLIGO design': ('aLIGOZeroDetHighPower', 10.0), 'A+': ('aLIGOAPlusDesignSensitivityT1800042', 10.0), 'Adv. Virgo': ('AdVDesignSensitivityP1200087', 10.0),
          'KAGRA': ('KAGRADesignSensitivityT1600593', 10.0), 'ET-D': ('EinsteinTelescopeP1600143', 3.0), 'CE': ('CosmicExplorerP1600143', 5.0)}
    PS = ec.network_psds({nm: ground_psd(*v) for nm, v in GD.items()}); fl_ = np.logspace(-5, 1, 4000); fd_ = np.logspace(-3, 3, 4000)   # LIGO entries: Hanford-Livingston network (effective noise)
    PS['LISA'] = (fl_, lisa_psd(fl_)); PS['Taiji'] = (fl_, ec.taiji_psd(fl_)); PS['TianQin'] = (fl_, tianqin_psd(fl_)); PS['DECIGO'] = (fd_, decigo_psd(fd_))
    _P1 = json.load(open(f'{O}/params.json')); SRC1 = _P1.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); Z1 = _P1.get('redshift', 0.0); DREF1 = SRC1[4]
    def peak_scale(src, z, flo):
        hp, hc = get_td_waveform(approximant=APPROX, mass1=src[0]*(1 + z), mass2=src[1]*(1 + z), spin1z=src[2], spin2z=src[3], distance=src[4], inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=flo)
        return float(np.abs(hp.numpy() - 1j*hc.numpy()).max())
    sc = peak_scale(SRC1, Z1, _P1.get('f_lower', 20.0))
    def _cs(x, v): return (lambda q, a=CubicSpline(x, v.real), b=CubicSpline(x, v.imag): a(q) + 1j*b(q))
    # re-formed signal (default scenario), same construction as reformed_cavity.py: H = H_surv/(1 - loop), loop = R_BH R_wall e^{i phi0} e^{-2ik r*_wall}; band grid dw = 1e-7 resolves the cavity lines
    EVS = [dict(lab=L1, col=C1E, mOm=float(wf[0] - kf[0]), TH=float(prm['T_H_over_Minv']), fH=_cs(wf, T*sq_fio*a_in0*scaleE*taper), fL=_cs(wf, R_in*sq_fio), sc=sc, Mf=Mf, Dref=DREF1,
                kc=lambda Mw: backreaction(Mw)['kc'], rsw=wall_rstar, gainjs=f'{O}/reformed_cavity.json', csv=pdet)]
    if EV2 is not None:
        e = EV2; c2 = 2*(1 + 1/np.sqrt(1 - e['chif']**2))
        EVS.append(dict(lab=L2, col=C2E, mOm=e['mOm'], TH=e['TH'], fH=_cs(e['wf'], e['N1']/e['RB']), fL=_cs(e['wf'], e['Rs']), sc=peak_scale(e['src'], e['z'], e['P'].get('f_lower', 20.0)), Mf=e['Mf'], Dref=e['src'][4],
                        kc=lambda Mw, e=e: ec.backreaction_net(e['prm'], Mw, e['chif'], e['P']['E_RD_phys_Msun']/e['Mf'], e['prm']['J_over_E_spectral'], 1.0)['kc'],
                        rsw=lambda Mw, c2=c2: -c2*np.log(Mw*Msun/M_Pl), gainjs=f'{A.out2}/reformed_cavity.json', csv=list(csv.DictReader(open(f'{A.out2}/backreaction/backreaction_detectability.csv')))))
    def reformed_spec(ev, M_det, M_src=None, N=None, phi0=0.0, dw=1e-7):
        M_src = M_det if M_src is None else M_src; kc_ = ev['kc'](M_det) if M_src == M_det else ev['kc_fixed']
        k = np.arange(-1.35*kc_, 1.35*kc_, dw); w = ev['mOm'] + k; W = np.exp(-np.abs(k)/(2*ev['TH']))*np.exp(1j*phi0)*np.exp(-2j*k*ev['rsw'](M_src))
        Hs = ev['fH'](w)*W*ec.window(k, kc_); lp = ev['fL'](w)*W
        return w, Hs*((1 - lp**N)/(1 - lp) if N else 1/(1 - lp))
    def hchar_w(ev, w, Hw, Mm_, Dd, pol):
        Ms = Mm_*MSUN_S; A_ = ev['sc']*(Mm_/ev['Mf'])*(ev['Dref']/Dd); f = w/(2*np.pi*Ms); return f, 2*f*A_*Ms*np.abs(Hw*(-2/w**2))*np.sqrt(pol)
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4)); fig.subplots_adjust(wspace=0.28)
    ax = axs[0]
    for nm, (fp_, Sp_) in PS.items(): ax.loglog(fp_, np.sqrt(fp_*Sp_), color=cols[nm], lw=0.9, ls='--' if nm == 'aLIGO O4' else '-')
    cases = [(EVS[0], 67.0, None, 410.0, 0.25, '67 $M_\\odot$, 410 Mpc'), (EVS[0], 1e6, None, 3000.0, 0.5, '$10^6M_\\odot$, 3 Gpc ($%s=%.2f$)' % (CHI, chif))]
    if EV2 is not None:
        EVS[1]['kc_fixed'] = EV2['kc']; cases.insert(1, (EVS[1], EV2['Mf'], ec.wall_mass(EV2['Mf'], EV2['z']), EV2['src'][4], 0.25, 'GW231123-like, %.1f Gpc' % (EV2['src'][4]/1e3)))
    f3chk = {}
    for ev, Mm_, Msrc_, Dd, pol, txt in cases:
        w_, H_ = reformed_spec(ev, Mm_, Msrc_); f_, h_ = hchar_w(ev, w_, H_, Mm_, Dd, pol); ok = h_ > h_.max()*1e-3; ax.loglog(f_[ok], h_[ok], color=ev['col'], lw=2.0, zorder=3)
        i = np.argmax(h_); ax.annotate(txt, (f_[i], h_[i]), xytext=(-4, 4), textcoords='offset points', fontsize=5.8, color=ev['col'], ha='right'); f3chk[txt] = dict(f_peak_Hz=float(f_[i]), hc_peak=float(h_[i]))
    for ev in EVS: ax.plot([], [], color=ev['col'], lw=2.0, label='re-formed Boltzmann, ' + ev['lab'])
    _w, _Hb = reformed_spec(EVS[0], Mf); _, _H1 = reformed_spec(EVS[0], Mf, N=1)
    print('Fig 3(a) check: Boltzmann re-formed gain at M_f, phi0=0 (flat weight):', f"{np.sqrt(np.sum(np.abs(_Hb)**2/_w**4)/np.sum(np.abs(_H1)**2/_w**4)):.3f}", '| h_c peaks:', f3chk)
    ax.set_xlim(1e-4, 4e3); ax.set_ylim(1e-25, 1e-17); ax.set_xlabel('frequency [Hz]'); ax.set_ylabel('$h_c$, noise $\\sqrt{fS_n}$'); ax.legend(loc='upper right', fontsize=6)
    ax.set_title('Re-formed signal: lines near $m\\Omega_H/2\\pi$', loc='left'); letter(ax, 'a')
    ax = axs[1]      # rho = G(M, phi0) rho_survivor; median over phi0 (line) and phi0 range (band); dashed: chi_f = 0.84 template
    for j, ev in enumerate(EVS):
        for nm in DETN:
            rr = [r for r in ev['csv'] if r['detector'] == nm]; Mm_ = np.array([float(r['M_msun']) for r in rr]); sB = np.array([float(r['snr_survivor_BR']) for r in rr])
            sB = np.where(np.isfinite(sB) & (sB > 0), sB, np.nan); g = [ec.reformed_gain(Mm_, 'Boltzmann', st, path=ev['gainjs']) for st in ('min', 'median', 'max')]
            if j == 0: ax.fill_between(Mm_, sB*g[0], sB*g[2], color=cols[nm], alpha=0.18, lw=0)
            ax.loglog(Mm_, sB*g[1], 'o-' if j == 0 else '--', color=cols[nm], ms=2.8, lw=1 if j == 0 else 0.9, label=ec.DET_LABEL.get(nm, nm) if j == 0 else None)
    ax.axhline(8, color='0.5', ls=':', lw=0.8); ax.set_ylim(1e-3, 1e6); ax.set_xlabel('detector-frame remnant mass $M_f$ [$M_\\odot$]'); ax.set_ylabel('face-on SNR')
    ax.legend(loc='upper center', ncol=6, fontsize=5.0, columnspacing=0.7, handlelength=1.4, bbox_to_anchor=(0.5, 1.0))
    ax.text(0.98, 0.87, 're-formed Boltzmann surface:\nsolid + band: $%s=%.2f$ ($\\phi_0$ range)\ndashed: $%s=%.2f$ (median $\\phi_0$)\nground @410 Mpc, space @3 Gpc' % (CHI, chif, CHI, EV2['chif'] if EV2 is not None else chif),
            transform=ax.transAxes, ha='right', va='top', fontsize=5.6)
    ax.set_title('Re-formed surface: SNR versus mass', loc='left'); letter(ax, 'b')
    fig.savefig(f'{FIG}/fig3_survivor_detectability.png', dpi=200, bbox_inches='tight'); plt.close(fig)
    json.dump(f3chk, open(f'{FIG}/fig3_check.json', 'w'), indent=1)

print('figures ->', FIG)
