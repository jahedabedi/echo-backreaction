#!/usr/bin/env python
"""
robustness_checks.py -- robustness of the backreaction-filtered survivor computed from the stored
pipeline outputs (echo_spectra.npz, params*.json).  Same survivor construction as backreaction_dip_figures.py:
survivor(w) = first reflection(w) x S(k; k_c),  k = w - m Omega_H,  k_c = pi / L*  (equal-area prescription, echo_common.backreaction).

Blocks (both walls are computed; the paper and Fig. 4 use only the Boltzmann surface, the perfect-wall entries are internal diagnostics):
  A  escape-window shape:  raised cosine (lo,hi) = (0.7,1.3) [paper], (0.8,1.2), (0.6,1.4), (0.5,1.5); top-hat; Gaussian (same integral);
     zero-phase Butterworth (order 4); causal (minimum-phase) Butterworth (order 4)
     -> survivor peak / merger peak, SNR (aLIGO O4 / CE at 67 Msun 410 Mpc; CE 300 Msun; LISA 3e6 Msun 3 Gpc), dip depth, hump separation, node offset
  B  escape threshold scale: k_c -> f k_c, f = 0.5, 0.75, 1.5, 2   (L* uncertain by a factor ~2)
  C  distinguishability of the walls: noise-weighted match between the Boltzmann and perfect survivors maximised over time and phase,
     and the SNR at which they become distinguishable,  rho_dist ~ 1/sqrt(2(1-match))  (Lindblom-Owen-Brown criterion, 1-sigma, one parameter)
  D  cosmology: fixed SOURCE-frame remnant mass, Planck18;  M_det = (1+z) M_src sets the frequencies and the surface logarithm, D_L(z) the amplitude, the wall
     logarithm uses M_src.  SNR vs z, and the horizon (SNR = 8) in z and D_L.
  E  bookkeeping: hole mass before absorption M_f (adopted) or M_f - E_in;  first-law check (kappa/8pi) dA = dM - Omega_H dJ > 0.
Writes  robustness.json  and  robustness_tables.txt  in --figdir.
Usage (from code/):  python robustness_checks.py --out ../precomputed_out --figdir ../paper/figures
"""
import os, json, argparse, warnings
import numpy as np
warnings.filterwarnings('ignore')
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
from scipy.optimize import brentq
from pycbc.waveform import get_td_waveform
HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, HERE); import echo_common as ec
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='../precomputed_out'); ap.add_argument('--figdir', default='../paper/figures'); A = ap.parse_known_args()[0]
O = A.out; FIG = A.figdir; os.makedirs(FIG, exist_ok=True)
MSUN_S = 4.925491025543576e-06

d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq_fio = d['sqrt_fin_over_fout']
R_B = d['R_wall']; I_in = d['incident_psi4_spectrum_rstar_m20']; S_E = d['echo_psi4_spectrum_equalE']
Mf, chif, rp, OmH, rs_wall0, rs_p = prm['M_f_Msun'], prm['chi_f'], prm['r_plus'], prm['Omega_H'], prm['rstar_wall_M'], prm['rstar_ref_M']
APPROX = prm.get('approximant', 'IMRPhenomT'); m = 2; dwf = wf[1] - wf[0]
a_in0 = Atr*I_in*np.exp(1j*kf*rs_p); W0 = R_B*np.exp(-2j*kf*rs_wall0)*sq_fio; j0 = np.argmin(np.abs(wf - 0.5))
scaleE = (S_E*(1 - R_in*W0)/(T*W0*a_in0))[j0].real
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import echo_common as _ect; taper = _ect.edge_taper(wf)        # edge tapers at the ends of the stored frequency grid (0.25-0.28 and 0.70-0.75 for the GW150914-like run; the grid follows the threshold with spin)
WALLS = {'Boltzmann': R_B, 'perfect': np.ones_like(wf)}
E_RD_frac = P['E_RD_phys_Msun']/Mf; wbar = np.sum(wf*np.abs(I_in)**2)/np.sum(np.abs(I_in)**2)
J_over_E = prm.get('J_over_E_spectral', m/wbar)
def br_of(M_msun, M_wall=None, E_frac=E_RD_frac): return ec.backreaction_net(prm, M_msun, chif, E_frac, J_over_E, 1.0, M_wall_msun=M_wall)
def first_spec(Rw, M_wall): return T*Rw*np.exp(-2j*kf*ec.wall_rstar(M_wall, chif))*sq_fio*a_in0*scaleE*taper
def survivor(Rw, M_wall, kind='raised-cosine', fk=1.0, E_frac=E_RD_frac, **kw):
    br = br_of(M_wall, E_frac=E_frac); return first_spec(Rw, M_wall)*ec.window(kf, fk*br['kc'], kind, **kw), br
def to_time(Sw, uu):
    out = np.zeros(len(uu), complex); kern = -2.0/wf**2
    for i0 in range(0, len(uu), 2000):
        us = uu[i0:i0+2000]; out[i0:i0+2000] = (np.exp(-1j*np.outer(us, wf)) @ (Sw*kern))*dwf/(2*np.pi)
    return out
def env_stats(h, uu, u_echo, kc):
    """the two largest local maxima of |h| within the survivor (|h| > 1e-3 max, |u - u_e| < 8/k_c) and the minimum between them"""
    e = np.abs(h); win = (np.abs(uu - u_echo) < 8.0/kc) & (e > 1e-3*e.max())
    loc = np.where(win[1:-1] & (e[1:-1] > e[:-2]) & (e[1:-1] >= e[2:]))[0] + 1
    if len(loc) < 2: return dict(peak=float(e.max()), dip_depth=float('nan'), hump_sep_M=float('nan'), node_minus_echo_M=float('nan'), t_peak_minus_echo_M=float(uu[np.argmax(e)] - u_echo))
    j1, j2 = sorted(loc[np.argsort(e[loc])[-2:]]); jm = j1 + np.argmin(e[j1:j2+1])
    return dict(peak=float(e.max()), dip_depth=float(e[jm]/min(e[j1], e[j2])), hump_sep_M=float(uu[j2] - uu[j1]), node_minus_echo_M=float(uu[jm] - u_echo),
                hump_ratio_early_late=float(e[j1]/e[j2]), t_peak_minus_echo_M=float(uu[np.argmax(e)] - u_echo))
PS = ec.all_psds(HERE)
SRC = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); ZS = P.get('redshift', 0.0); FLOW = P.get('f_lower', 20.0)      # strain scale from the run's own source: detector-frame masses (1+z) m, at the reference distance 410 Mpc
hp, hc = get_td_waveform(approximant=APPROX, mass1=SRC[0]*(1 + ZS), mass2=SRC[1]*(1 + ZS), spin1z=SRC[2], spin2z=SRC[3], distance=410.0, inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=FLOW)
sc = float(np.abs(hp.numpy() - 1j*hc.numpy()).max())
def snr(Sw, M_det, D, det): return ec.snr(Sw*(-2/wf**2), wf, M_det, D, *PS[det], 0.5 if det in ec.SPACE else 0.25, sc, Mf)
CASES = [('aLIGO O4', 67.0, 410.0), ('CE', 67.0, 410.0), ('CE', 300.0, 410.0), ('ET-D', 1200.0, 410.0), ('LISA', 3e6, 3000.0)]
def case_key(c): return f'{c[0]} {c[1]:g} Msun {c[2]:g} Mpc'
br0 = br_of(Mf); kc0 = br0['kc']; u_echo = -2*br0['rs_wall']; uu = np.arange(u_echo - 2500, u_echo + 2500, 1.0)
res = dict(approximant=APPROX, J_over_E=J_over_E, L_star=br0['Lstar'], k_c=kc0)
lines = []
def row(label, kind='raised-cosine', fk=1.0, **kw):
    out = {}
    for nm, Rw in WALLS.items():
        Sv = {M_: survivor(Rw, M_, kind, fk, **kw)[0] for M_ in sorted({c[1] for c in CASES})}
        st = env_stats(to_time(survivor(Rw, Mf, kind, fk, **kw)[0], uu), uu, u_echo, fk*kc0)
        st['snr'] = {case_key(c): snr(Sv[c[1]], c[1], c[2], c[0]) for c in CASES}
        out[nm] = st
    out['P_over_B_peak'] = out['perfect']['peak']/out['Boltzmann']['peak']
    out['P_over_B_snr'] = {k: out['perfect']['snr'][k]/out['Boltzmann']['snr'][k] for k in out['Boltzmann']['snr']}
    b, p = out['Boltzmann'], out['perfect']
    lines.append(f"{label:34s} peak B {b['peak']:.3e} P/B {out['P_over_B_peak']:.3f} | SNR B: O4 {b['snr'][case_key(CASES[0])]:.4f} CE62 {b['snr'][case_key(CASES[1])]:.3f} "
                 f"CE300 {b['snr'][case_key(CASES[2])]:.2f} ET1200 {b['snr'][case_key(CASES[3])]:.2f} LISA {b['snr'][case_key(CASES[4])]:.2f} | P/B SNR {min(out['P_over_B_snr'].values()):.3f}-{max(out['P_over_B_snr'].values()):.3f} "
                 f"| dip B/P {b['dip_depth']:.3f}/{p['dip_depth']:.3f} sep B/P {b['hump_sep_M']:.0f}/{p['hump_sep_M']:.0f} M node B {b['node_minus_echo_M']:+.0f} M, humps early/late {b.get('hump_ratio_early_late', float('nan')):.2f}")
    return out
# ---------------------------------------------------------------- A, B
WINS = [('raised cosine 0.7-1.3 (paper)', 'raised-cosine', dict(lo=0.7, hi=1.3)), ('raised cosine 0.8-1.2', 'raised-cosine', dict(lo=0.8, hi=1.2)),
        ('raised cosine 0.6-1.4', 'raised-cosine', dict(lo=0.6, hi=1.4)), ('raised cosine 0.5-1.5', 'raised-cosine', dict(lo=0.5, hi=1.5)),
        ('top-hat |k|<k_c', 'top-hat', {}), ('Gaussian (same integral)', 'gaussian', {}), ('Butterworth n=4, zero phase', 'butterworth', {}),
        ('Butterworth n=4, causal', 'causal-butterworth', {})]
lines.append('== A: escape-window shape (k_c from the equal-area prescription) ==')
res['window_shape'] = {lab: row(lab, kind, 1.0, **kw) for lab, kind, kw in WINS}
lines.append('== B: escape threshold k_c -> f k_c (raised cosine 0.7-1.3) ==')
res['kc_scale'] = {f: row(f'f = {f}', 'raised-cosine', f) for f in (0.5, 0.75, 1.0, 1.5, 2.0)}
# ---------------------------------------------------------------- C  match between the walls
def match(S1, S2, M_det, det):
    """max over time and phase of the noise-weighted overlap of two strain spectra on the uniform w grid (inverse FFT over time shifts)"""
    f = wf/(2*np.pi*M_det*MSUN_S); fp, Sp = PS[det]; ok = (f > fp[0]) & (f < fp[-1]); Sn = np.where(ok, np.interp(f, fp, Sp), np.inf)
    h1 = S1*(-2/wf**2); h2 = S2*(-2/wf**2); integrand = h1*np.conj(h2)/Sn
    N = 1 << int(np.ceil(np.log2(len(wf)*8))); z = np.fft.ifft(integrand, n=N)*N
    n1 = np.sqrt(np.sum(np.abs(h1)**2/Sn)); n2 = np.sqrt(np.sum(np.abs(h2)**2/Sn)); return float(np.abs(z).max()/(n1*n2))
lines.append('== C: Boltzmann vs perfect survivor: match (max over t, phase) and distinguishability SNR 1/sqrt(2(1-M)) ==')
res['match'] = {}
for lab, kind, kw in WINS[:1] + WINS[4:5] + WINS[7:8]:
    for det, M_, D_ in CASES:
        SB = survivor(R_B, M_, kind, **kw)[0]; SP = survivor(np.ones_like(wf), M_, kind, **kw)[0]; mt = match(SB, SP, M_, det)
        rho = 1/np.sqrt(2*max(1 - mt, 1e-16)); res['match'][f'{lab} | {det} {M_:g}'] = dict(match=mt, rho_dist=float(rho))
        lines.append(f"{lab:34s} {det:9s} {M_:>9g} Msun: match = {mt:.6f}, 1-match = {1-mt:.2e}, distinguishable at SNR ~ {rho:.1f}")
# also: the first (unfiltered) reflection, for contrast
for det, M_, D_ in CASES[:1] + CASES[4:]:
    mt = match(first_spec(R_B, M_), first_spec(np.ones_like(wf), M_), M_, det); res['match'][f'first reflection | {det} {M_:g}'] = dict(match=mt, rho_dist=float(1/np.sqrt(2*(1 - mt))))
    lines.append(f"{'first reflection (no filter)':34s} {det:9s} {M_:>9g} Msun: match = {mt:.4f}, distinguishable at SNR ~ {1/np.sqrt(2*(1-mt)):.1f}")
# ---------------------------------------------------------------- D  cosmology (Planck18)
from astropy.cosmology import Planck18
lines.append('== D: fixed source-frame remnant, Planck18: SNR(z) and the SNR=8 horizon (Boltzmann; perfect in brackets) ==')
res['cosmology'] = {}
def snr_z(nm, Msrc, z, det):
    Mdet = (1 + z)*Msrc; DL = Planck18.luminosity_distance(z).value
    Mw = float(ec.wall_mass_from_source(Msrc, z)); Sw = first_spec(WALLS[nm], Mw)*ec.window(kf, br_of(Mdet, M_wall=Mw)['kc'])         # wall logarithm and L* from the detector-frame mass (echo_common.WALL_FRAME)
    return snr(Sw, Mdet, DL, det)
for det, Msrc in (('CE', 300.0), ('CE', 600.0), ('ET-D', 1200.0), ('LISA', 3e6), ('LISA', 1e7), ('Taiji', 3e6), ('DECIGO', 1e5)):
    zs = np.array([0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]); out = {}
    for nm in WALLS:
        sn = np.array([snr_z(nm, Msrc, z, det) for z in zs])
        f8 = lambda z: snr_z(nm, Msrc, z, det) - 8.0
        zh = float(brentq(f8, 1e-4, 20.0, xtol=1e-6)) if f8(1e-4) > 0 > f8(20.0) else (float('nan') if f8(1e-4) < 0 else float('inf'))
        out[nm] = dict(z=zs.tolist(), snr=sn.tolist(), z_horizon=zh, DL_horizon_Mpc=float(Planck18.luminosity_distance(zh).value) if np.isfinite(zh) else zh)
    # naive (old) scaling: detector-frame mass = M_src, Euclidean D
    for nm, N_ in (('Boltzmann', 100), ('perfect', 100), ('perfect', 1000)):      # re-formed surface (default): rho = G(M_src) x rho_survivor
        tag = nm if nm == 'Boltzmann' else f'perfect_N{N_}'; out[f'reformed_{tag}'] = {}
        for st in ('min', 'max'):
            gz = lambda z: float(ec.reformed_gain(float(ec.wall_mass_from_source(Msrc, z)), nm, st, N_, path=os.path.join(os.path.abspath(O), 'reformed_cavity.json'))); f8 = lambda z: gz(z)*snr_z(nm, Msrc, z, det) - 8.0     # gain of this run at the mass of the surface logarithm
            g = np.array([gz(z) for z in zs])
            zh = float(brentq(f8, 1e-4, 20.0, xtol=1e-6)) if f8(1e-4) > 0 > f8(20.0) else (float('nan') if f8(1e-4) < 0 else float('inf'))
            out[f'reformed_{tag}'][st] = dict(gain=g.tolist(), snr=(g*np.array(out[nm]['snr'])).tolist(), z_horizon=zh, DL_horizon_Mpc=float(Planck18.luminosity_distance(zh).value) if np.isfinite(zh) else zh)
    res['cosmology'][f'{det} {Msrc:g}'] = out
    b, p = out['Boltzmann'], out['perfect']
    lines.append(f"{det:7s} M_src={Msrc:<8g}: SNR at z={zs[2]}: {b['snr'][2]:.3g} [{p['snr'][2]:.3g}], z={zs[5]}: {b['snr'][5]:.3g} [{p['snr'][5]:.3g}]; horizon z = {b['z_horizon']:.3g} [{p['z_horizon']:.3g}], D_L = {b['DL_horizon_Mpc']:.4g} [{p['DL_horizon_Mpc']:.4g}] Mpc")
# wall-logarithm effect alone (M_src vs M_det in the log), at z = 1
for Msrc in (62.0, 3e6):
    z = 1.0; a1 = br_of((1 + z)*Msrc, M_wall=Msrc); a2 = br_of((1 + z)*Msrc)
    lines.append(f"wall log with M_src vs M_det at z=1, M_src={Msrc:g}: L* = {a1['Lstar']:.2f} vs {a2['Lstar']:.2f} M; first-echo delay {-2*a1['rs_wall']:.1f} vs {-2*a2['rs_wall']:.1f} M")
# ---------------------------------------------------------------- E  bookkeeping and first law
g1 = br_of(Mf); g2 = br_of(Mf, E_frac=E_RD_frac/(1 - E_RD_frac))
lines.append('== E: bookkeeping and first law ==')
lines.append(f"L* (hole before absorption = M_f) = {g1['Lstar']:.3f} M;  (= M_f - E_in, i.e. M_f after absorption) = {g2['Lstar']:.3f} M")
for eps in (1e-4, 1e-2, 1.0):
    g = ec.backreaction_net(prm, Mf, chif, E_RD_frac, J_over_E, eps); _blk = prm.get('pre_absorption_mapping') or {}
    ah = _blk['chi_pre'] if _blk.get('settled_is_remnant') else chif        # the hole that absorbs the packet (dM, dJ, dA_rel are in units of its mass): the progenitor for settled-remnant runs
    rph = 1 + np.sqrt(1 - ah**2); rmh = 1 - np.sqrt(1 - ah**2); kap = (rph - rmh)/(2*(rph**2 + ah**2))
    lhs = kap/(8*np.pi)*g['dA_rel']*4*np.pi*(rph**2 + ah**2); rhs = g['dM'] - ah/(2*rph)*g['dJ']
    lines.append(f"eps_E={eps:g}: (kappa/8pi) dA = {lhs:.4e},  dM - Omega_H dJ = {rhs:.4e} (ratio {lhs/rhs:.5f}), dA/A = {g['dA_rel']:.3e} > 0: {g['dA_rel'] > 0}")
res['bookkeeping'] = dict(Lstar_Mbefore_Mf=g1['Lstar'], Lstar_Mbefore_Mf_minus_Ein=g2['Lstar'])
json.dump(res, open(f'{FIG}/robustness.json', 'w'), indent=1)
open(f'{FIG}/robustness_tables.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))

# ---------------------------------------------------------------- Fig. 4 (v5): robustness of the survivor
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
def letter(ax, l): ax.text(-0.14, 1.07, l, transform=ax.transAxes, fontweight='bold', fontsize=10)
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8)); fig.subplots_adjust(wspace=0.32)
ax = axs[0]; uu2 = np.arange(u_echo - 1500, u_echo + 1500, 1.0)
for (lab, kind, kw), col, ls in zip([WINS[0], WINS[4], WINS[5], WINS[6], WINS[7]], ['C3', 'C0', 'C2', 'C1', 'k'], ['-', '--', '-.', ':', '-']):
    e = np.abs(to_time(survivor(R_B, Mf, kind, **kw)[0], uu2)); ax.plot(uu2 - u_echo, e/e.max(), color=col, ls=ls, lw=1.6 if kind == 'raised-cosine' else 1.0, label=lab.replace(' (paper)', ' (adopted)').replace('|k|<k_c', '$|k|<k_c$').replace('n=4', '$n=4$'))
ax.axvline(0, color='0.6', lw=0.6); ax.set_xlim(-1200, 1500); ax.set_ylim(0, 1.62); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xlabel('$u-u_e$ [$M_f$]'); ax.set_ylabel('survivor envelope $|h|/|h|_{\\rm max}$ (Boltzmann)')
ax.legend(loc='upper center', ncol=2, fontsize=6, handlelength=2.2, columnspacing=1.0); ax.set_title('A dip for every filter shape; causal filter delays it', loc='left'); letter(ax, 'a')
ax = axs[1]; fs = sorted([f for f in res['kc_scale'] if float(f) != 1.0], key=float); fsv = [float(f) for f in fs]
fsv_all = sorted([1.0] + fsv)
for j, (det, M_, D_) in enumerate(CASES):
    ck = case_key(CASES[j]); ref = res['window_shape'][WINS[0][0]]['Boltzmann']['snr'][ck]
    ax.plot([1.0] + fsv, [1.0] + [res['kc_scale'][f]['Boltzmann']['snr'][ck]/ref for f in fs], 'o-', ms=3, lw=1, color=['k', 'C1', 'C1', 'C2', 'C4'][j], alpha=1 if j != 1 else 0.5,
            label=f'{ec.DET_LABEL.get(det, det)}, {M_:g} $M_\\odot$' if M_ < 1e5 else f'{det}, $3\\times10^6M_\\odot$')
ff = np.geomspace(0.45, 2.2, 50); ax.plot(ff, ff**1.5, color='0.5', lw=0.7, ls=':', label='$\\propto(k_c/k_c^{\\rm eq})^{3/2}$')
ck0 = case_key(CASES[0]); ref0 = res['window_shape'][WINS[0][0]]['Boltzmann']['snr'][ck0]
for (lab, kind, kw), mk, txt in zip(WINS[1:8], ['>', '<', 'x', 's', 'D', '^', 'v'], [None, None, None, 'top-hat', 'Gaussian', None, 'Butterworth']):
    v = res['window_shape'][lab]['Boltzmann']['snr'][ck0]/ref0; ax.plot([1.0], [v], mk, mfc='none', color='0.3', ms=5, mew=0.8)
    if txt: ax.annotate(txt, (1.0, v), xytext=(1.12, v), fontsize=6, va='center', ha='left')
ax.text(0.98, 0.04, 'open symbols: other filter shapes at $k_c^{\\rm eq}$ (LIGO H-L O4, 67 $M_\\odot$)', transform=ax.transAxes, ha='right', fontsize=6)
ax.set_xscale('log'); ax.set_yscale('log'); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([0.5, 0.75, 1, 1.5, 2]); ax.set_xticklabels(['0.5', '0.75', '1', '1.5', '2'])
ax.set_xlabel('escape half-width / equal-area value, $k_c/k_c^{\\rm eq}$'); ax.set_ylabel('survivor SNR / adopted (Boltzmann)')
ax.legend(loc='upper left', fontsize=6); ax.set_title('Survivor SNR scales with the escape width', loc='left'); letter(ax, 'b')
ax = axs[2]; zz = np.geomspace(0.005, 8, 60)
for (det, Msrc), col in zip([('CE', 300.0), ('CE', 600.0), ('ET-D', 1200.0), ('LISA', 3e6), ('LISA', 1e7), ('Taiji', 3e6), ('DECIGO', 1e5)], ['C1', 'C3', 'C2', 'C4', 'C9', 'teal', 'C5']):
    for nm, ls, lw in (('Boltzmann', '-', 1.4),):
        y = [snr_z(nm, Msrc, z, det) for z in zz]; ax.loglog(zz, y, color=col, ls=ls, lw=lw, label=(f'{ec.DET_LABEL.get(det, det)}, ' + (f'{Msrc:g}' if Msrc < 1e4 else f'$10^{{{np.log10(Msrc):.0f}}}$' if abs(np.log10(Msrc) % 1) < 1e-9 else f'$3\\times10^{{{np.floor(np.log10(Msrc)):.0f}}}$') + ' $M_\\odot$') if nm == 'Boltzmann' else None)
ax.axhline(8, color='0.5', ls=':', lw=0.8); ax.set_xlim(0.005, 8); ax.set_ylim(0.3, 3e4); ax.legend(loc='upper right', fontsize=6); ax.set_xlabel('redshift $z$ (Planck18)'); ax.set_ylabel('face-on survivor SNR')
ax.set_title('Reach at fixed source-frame mass', loc='left'); letter(ax, 'c'); 
fig.savefig(f'{FIG}/fig4_robustness.png', dpi=200, bbox_inches='tight'); plt.close(fig); print('figure ->', f'{FIG}/fig4_robustness.png')
