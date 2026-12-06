#!/usr/bin/env python
"""
waterfall_plot.py -- LISA-style waterfall plots of the backreaction-filtered echo survivor: optimal SNR contours in the
(source-frame remnant mass, redshift) plane for all ten detectors (Fig. 5: seven ground-based, Fig. 6: three space-based).
Same model and conventions as robustness_checks.py block D (paper v5, Table III / Fig. 4c):
  survivor(w) = first reflection(w; surface at r*_wall(M_src)) x S(k; k_c(M_src)),  raised-cosine filter (adopted), eps_E = 1,
  source shape (q, spins) of the run (--out) rescaled in mass; detector-frame mass M_det = (1+z) M_src, D_L(z) from Planck18;
  ground: LIGO = Hanford-Livingston network (echo_common.hl_network), other detectors = single interferometer with F+ = 1; face-on; space: sky- and polarisation-averaged PSD, face-on.
Writes  <figdir>/fig5_waterfall_ground.png, fig6_waterfall_space.png, waterfall_survivor.npz (SNR grids), waterfall_summary.json (SNR-8 reach).
Usage (from code/):  python waterfall_plot.py --out ../runs/V0 --figdir ../runs/V0/figs
"""
import os, json, argparse, warnings
import numpy as np
warnings.filterwarnings('ignore')
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
from pycbc.waveform import get_td_waveform
from astropy.cosmology import Planck18
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, HERE); import echo_common as ec
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='../runs/V0'); ap.add_argument('--figdir', default='../runs/V0/figs'); ap.add_argument('--nm', type=int, default=56); ap.add_argument('--nz', type=int, default=56)
A = ap.parse_args(); O = A.out; FIG = A.figdir; os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------- stored spectra (identical construction to robustness_checks.py)
d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq_fio = d['sqrt_fin_over_fout']
R_B = d['R_wall']; I_in = d['incident_psi4_spectrum_rstar_m20']; S_E = d['echo_psi4_spectrum_equalE']
Mf, chif, rs_wall0, rs_p = prm['M_f_Msun'], prm['chi_f'], prm['rstar_wall_M'], prm['rstar_ref_M']; m = 2
a_in0 = Atr*I_in*np.exp(1j*kf*rs_p); W0 = R_B*np.exp(-2j*kf*rs_wall0)*sq_fio; j0 = np.argmin(np.abs(kf - 0.02))
scaleE = (S_E*(1 - R_in*W0)/(T*W0*a_in0))[j0].real
w_lo, w_hi = wf[0], wf[-1]; taper = np.ones_like(wf); e1 = wf < w_lo + 0.03; e2 = wf > w_hi - 0.05          # edge tapers of the stored window (V0: 0.28 / 0.70)
taper[e1] = 0.5 - 0.5*np.cos(np.pi*(wf[e1] - w_lo)/0.03); taper[e2] = 0.5 + 0.5*np.cos(np.pi*(wf[e2] - (w_hi - 0.05))/0.05)
WALLS = {'Boltzmann': R_B}                                     # a perfect wall is ergoregion-unstable and is not used
E_RD_frac = P['E_RD_phys_Msun']/Mf; wbar = np.sum(wf*np.abs(I_in)**2)/np.sum(np.abs(I_in)**2); J_over_E = prm.get('J_over_E_spectral', m/wbar)
def survivor_H(Rw, M_src):
    """dimensionless strain spectrum of the survivor (FT of h/|h|_peak); depends on the mass only through the surface logarithm (M_src here: the mass in that logarithm, echo_common.wall_mass_from_source)"""
    br = ec.backreaction_net(prm, M_src, chif, E_RD_frac, J_over_E, 1.0)
    S1 = T*Rw*np.exp(-2j*kf*ec.wall_rstar(M_src, chif))*sq_fio*a_in0*scaleE*taper
    return S1*ec.window(kf, br['kc'])*(-2/wf**2)
PS = ec.all_psds(HERE)
SRC = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); ZS = P.get('redshift', 0.0); DREF = SRC[4]
hp, hc = get_td_waveform(approximant=prm.get('approximant', 'IMRPhenomT'), mass1=SRC[0]*(1 + ZS), mass2=SRC[1]*(1 + ZS), spin1z=SRC[2], spin2z=SRC[3], distance=DREF,
                         inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=P.get('f_lower', 20.0))
sc = float(np.abs(hp.numpy() - 1j*hc.numpy()).max())
def snr(H, M_det, D_L, det): return ec.snr(H, wf, M_det, D_L, *PS[det], 0.5 if det in ec.SPACE else 0.25, sc, Mf, D_ref=DREF)

# ---------------------------------------------------------------- grids (all ten detectors)
GROUND = ['aLIGO O4', 'aLIGO design', 'A+', 'Adv. Virgo', 'KAGRA', 'ET-D', 'CE']
SPACE = ['LISA', 'Taiji', 'TianQin', 'DECIGO']
MRANGE = {**{d: (10.0, 1e4) for d in GROUND}, 'LISA': (1e4, 1e9), 'Taiji': (1e4, 1e9), 'TianQin': (1e4, 1e9), 'DECIGO': (1e2, 1e7)}
ZRANGE = {**{d: (3e-4, 0.1) for d in GROUND[:5]}, 'ET-D': (1e-3, 3.0), 'CE': (1e-3, 3.0), **{d: (1e-2, 20.0) for d in SPACE}}
res = {}; summ = {}
def z_reach(Ms, zz, G):
    """largest z at which SNR >= 8 for some mass (log-log interpolation of the last crossing in each mass column) and that mass"""
    best = (float('nan'), float('nan'))
    for j in range(G.shape[1]):
        c = G[:, j]; ok = np.where(c >= 8)[0]
        if len(ok) == 0: continue
        i = ok.max()
        if i == len(zz) - 1: zr = zz[-1]
        else:
            l1, l2 = np.log(c[i]), np.log(max(c[i + 1], 1e-30)); t = (l1 - np.log(8))/(l1 - l2); zr = float(np.exp(np.log(zz[i]) + t*(np.log(zz[i + 1]) - np.log(zz[i]))))
        if not np.isfinite(best[0]) or zr > best[0]: best = (zr, float(Ms[j]))
    return best
for det in GROUND + SPACE:
    Ms = np.geomspace(*MRANGE[det], A.nm); zz = np.geomspace(*ZRANGE[det], A.nz); DL = Planck18.luminosity_distance(zz).value
    for nm, Rw in WALLS.items():
        G = np.zeros((A.nz, A.nm))
        for j, Msrc in enumerate(Ms):
            H = survivor_H(Rw, Msrc) if ec.WALL_FRAME == 'source' else None
            for i in range(A.nz): G[i, j] = snr(H if H is not None else survivor_H(Rw, float(ec.wall_mass_from_source(Msrc, zz[i]))), (1 + zz[i])*Msrc, DL[i], det)   # surface logarithm and k_c: detector-frame mass
        res[(det, nm)] = (Ms, zz, G)
        zr, Mr = z_reach(Ms, zz, G)
        win = Ms[(G[0] >= 8)]                                    # SNR-8 mass window at the lowest z of the panel
        summ[f'{det}|{nm}'] = dict(z8_max=zr, D_L8_Mpc=float(Planck18.luminosity_distance(zr).value) if np.isfinite(zr) else float('nan'), M_at_z8_max=Mr,
                                   snr_max=float(G.max()), z_min=float(zz[0]), window_at_zmin=[float(win.min()), float(win.max())] if len(win) else None)
    b = summ[f'{det}|Boltzmann']
    print(f"{det:13s}: max SNR {b['snr_max']:.3g}; SNR-8 reach z = {b['z8_max']:.3g} (D_L {b['D_L8_Mpc']:.3g} Mpc) at M_src ~ {b['M_at_z8_max']:.3g}; "
          f"window at z={b['z_min']:g}: {b['window_at_zmin']}")
# re-formed Boltzmann surface (default; reformed_cavity.py of this run): rho = G(mass in the surface logarithm, phi0) x rho_survivor, G detector-independent
GPATH = os.path.abspath(f'{O}/reformed_cavity.json')
for det in GROUND + SPACE:
    for nm in ('Boltzmann',):
        Ms, zz, G = res[(det, nm)]; tag = nm
        for st in ('min', 'max', 'median'):
            Gr = G*ec.reformed_gain(ec.wall_mass_from_source(Ms[None, :], zz[:, None]), nm, st, path=GPATH); zr, Mr = z_reach(Ms, zz, Gr)
            summ[f'{det}|{tag}|reformed_{st}'] = dict(z8_max=zr, D_L8_Mpc=float(Planck18.luminosity_distance(zr).value) if np.isfinite(zr) else float('nan'), M_at_z8_max=Mr, snr_max=float(Gr.max()))
    print(f"{det:13s} re-formed reach z8: B {summ[f'{det}|Boltzmann|reformed_min']['z8_max']:.3g}-{summ[f'{det}|Boltzmann|reformed_max']['z8_max']:.3g}")
summ['template'] = dict(run=O, chi_f=chif, M_f_Msun=Mf, source=SRC, redshift=ZS, E_net_over_gross=prm.get('E_net_over_gross'))
np.savez_compressed(f'{FIG}/waterfall_survivor.npz', **{f'{det}|{nm}|{k}': v for (det, nm), (Ms, zz, G) in res.items() for k, v in (('M', Ms), ('z', zz), ('snr', G))})
json.dump(summ, open(f'{FIG}/waterfall_summary.json', 'w'), indent=1)

# ---------------------------------------------------------------- figures: ground (7 panels) and space (3 panels)
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False})
LEV = [1, 3, 8, 30, 100, 300, 1000, 3000, 1e4]
from astropy.cosmology import z_at_value; import astropy.units as u_
NAMES = {'aLIGO O4': 'LIGO Hanford-Livingston, O4 (high)', 'aLIGO design': 'LIGO Hanford-Livingston, design', 'A+': 'LIGO Hanford-Livingston, A+', 'Adv. Virgo': 'Advanced Virgo (design)', 'KAGRA': 'KAGRA (design)',
         'ET-D': 'Einstein Telescope (ET-D)', 'CE': 'Cosmic Explorer', 'LISA': 'LISA', 'Taiji': 'Taiji', 'TianQin': 'TianQin', 'DECIGO': 'DECIGO'}
def panel(ax, det, let, ylab=True, rlab=True):
    Ms, zz, G = res[(det, 'Boltzmann')]
    cf = ax.contourf(Ms, zz, np.where(G > 0.3, G, np.nan), levels=LEV + [3e4], norm=LogNorm(1, 3e4), cmap='viridis')
    if (G >= 30).any():
        cl = ax.contour(Ms, zz, G, levels=[l for l in (30, 100, 1000) if G.max() > l], colors='w', linewidths=0.5, alpha=0.7); ax.clabel(cl, fmt='%g', fontsize=6)
    if (G >= 8).any(): ax.contour(Ms, zz, G, levels=[8], colors='w', linewidths=1.8)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(Ms[0], Ms[-1]); ax.set_ylim(zz[0], zz[-1]); ax.set_facecolor('0.88')
    ax.set_xlabel('source-frame $M_f^{\\rm src}$ [$M_\\odot$]')
    if ylab: ax.set_ylabel('redshift $z$')
    ax.set_title(NAMES[det], loc='left'); ax.text(-0.16, 1.05, let, transform=ax.transAxes, fontweight='bold', fontsize=10)
    DLT = [v for v in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0, 100.0) if Planck18.luminosity_distance(zz[0]).value/1e3 < v < Planck18.luminosity_distance(zz[-1]).value/1e3]
    sec = ax.twinx(); sec.set_yscale('log'); sec.set_ylim(ax.get_ylim()); sec.set_yticks([float(z_at_value(Planck18.luminosity_distance, v*u_.Gpc)) for v in DLT])
    sec.set_yticklabels([f'{v:g}' for v in DLT]); sec.minorticks_off()
    if rlab: sec.set_ylabel('$D_L$ [Gpc]')
    b = summ[f'{det}|Boltzmann']
    if np.isfinite(b['z8_max']): ax.text(0.97, 0.95, f"SNR 8 to $z={b['z8_max']:.2g}$", transform=ax.transAxes, ha='right', va='top', fontsize=6.5, color='w',
                                         bbox=dict(boxstyle='round,pad=0.2', fc='0.25', ec='none', alpha=0.7))
    return cf
fig, axs = plt.subplots(2, 4, figsize=(14.5, 6.6)); fig.subplots_adjust(wspace=0.5, hspace=0.42)
for k, (det, ax) in enumerate(zip(GROUND, axs.flat)): cf = panel(ax, det, 'abcdefg'[k], ylab=(k % 4 == 0), rlab=(k % 4 == 3 or k == 6))
ax = axs.flat[7]; ax.axis('off')
ax.plot([], [], color='w', lw=1.8, label='SNR 8, Boltzmann surface')
ax.plot([], [], color='w', lw=0.5, label='SNR 30, 100, 1000 (Boltzmann)')
ax.legend(loc='upper left', fontsize=7, facecolor='0.35', framealpha=0.9, frameon=True, labelcolor='w')
cax = ax.inset_axes([0.05, 0.18, 0.9, 0.09]); TK = [1, 8, 100, 1000, 1e4]; cb = fig.colorbar(cf, cax=cax, orientation='horizontal', ticks=TK); cb.ax.set_xticklabels([f'{v:g}' for v in TK], fontsize=6.5)
cb.set_label('optimal face-on survivor SNR (Boltzmann, $\\epsilon_E=1$)', fontsize=7)
fig.savefig(f'{FIG}/fig5_waterfall_ground.png', dpi=200, bbox_inches='tight'); plt.close(fig)
fig, axs = plt.subplots(1, 4, figsize=(18.5, 3.9)); fig.subplots_adjust(wspace=0.45)
for k, (det, ax) in enumerate(zip(SPACE, axs)): cf = panel(ax, det, 'abcd'[k], ylab=(k == 0), rlab=True)
axs[0].plot([], [], color='w', lw=1.8, label='SNR 8, Boltzmann')
axs[0].legend(loc='upper left', fontsize=6, facecolor='0.3', framealpha=0.7, frameon=True, labelcolor='w')
cb = fig.colorbar(cf, ax=axs, shrink=0.9, pad=0.06, ticks=LEV); cb.ax.set_yticklabels([f'{v:g}' for v in LEV]); cb.set_label('optimal face-on survivor SNR\n(Boltzmann, $\\epsilon_E=1$)')
fig.savefig(f'{FIG}/fig6_waterfall_space.png', dpi=200, bbox_inches='tight'); plt.close(fig)
print('figures ->', f'{FIG}/fig5_waterfall_ground.png', f'{FIG}/fig6_waterfall_space.png')
