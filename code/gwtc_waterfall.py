#!/usr/bin/env python
"""Backreaction-filtered echoes of the confident LVK binary-black-hole detections (FAR < 1e-3 /yr) in Advanced LIGO (O4 and design) and A+.

Events: populations/gwtc/confident_bbh.json (GWOSC event API, latest LVK catalogue per event; median source-frame m1, m2, chi_eff, z and
final mass). Remnant spin: aligned-spin HBR2016 fit with chi1z = chi2z = chi_eff (GWOSC gives no final spin; in-plane spins are ignored,
so strongly precessing systems such as GW231123 get a lower chi_f than published).
Signal: same spin-aware construction as population_rates.py -- survivor of the chi_f templates (runs/T_chi*, V0, GW231123) rescaled to the
source-frame final mass, detector-frame mass (1+z) M_f, Planck18 D_L(z), amplitude x eta/eta_T, ln(SNR) interpolated linearly in chi_f,
re-formed Boltzmann gain G(M, phi0) of each template (median over phi0, and its min/max); single reflection without G.
SNR: optimal face-on SNR of the LIGO Hanford-Livingston network (both detectors, quadrature sum, best sky position; echo_common.hl_network), eps_E = 1 (gross absorbed energy = E_RD), adopted filter.
Detectors: Advanced LIGO O4 (high), Advanced LIGO design, A+ (the figure shows O4 and A+; design is in the CSV/JSON only).
The same events are also evaluated for one ET-D and one CE interferometer (face-on, overhead; CSV/JSON only: keys above5, top5_3G, n_above).
Outputs: figs/fig_gwtc_waterfall_2G.png, figs/gwtc_echo_snr.csv, figs/gwtc_echo_snr.json
Usage (from code/): python gwtc_waterfall.py --figdir ../runs/V0/figs
"""
import os, sys, json, csv, argparse, warnings
import numpy as np
warnings.filterwarnings('ignore')
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
from pycbc.waveform import get_td_waveform
from astropy.cosmology import Planck18
from scipy.interpolate import RegularGridInterpolator
from lalinference.imrtgr import nrutils as nr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
TDEF = ['../runs/T_chi0p40', '../runs/T_chi0p55', '../runs/T_chi0p65', '../runs/V0', '../runs/T_chi0p78', '../runs/T_chi0p795', '../runs/T_chi0p81', '../runs/T_chi0p825', '../runs/GW231123', '../runs/T_chi0p90', '../runs/T_chi0p95']
ap = argparse.ArgumentParser(); ap.add_argument('--events', default='../populations/gwtc/confident_bbh.json'); ap.add_argument('--figdir', default='../runs/V0/figs')
ap.add_argument('--plane', default='../runs/V0', help='template of the colour plane'); ap.add_argument('--nm', type=int, default=64); ap.add_argument('--nz', type=int, default=56)
A = ap.parse_args(); os.makedirs(A.figdir, exist_ok=True)
PS = ec.all_psds(HERE); DETS = ['aLIGO O4', 'aLIGO design', 'A+', 'ET-D', 'CE']   # ET-D, CE: the same observed events as a single third-generation interferometer would have seen them (JSON/CSV only)

class Template:
    def __init__(self, O):
        d = np.load(f'{O}/echo_spectra.npz'); self.prm = prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
        self.name = ec.canonical_run_name(os.path.basename(O.rstrip('/'))); self.wf = d['omega']; self.kf = d['k']
        self.Mf, self.chif, rs0 = prm['M_f_Msun'], prm['chi_f'], prm['rstar_wall_M']; self.z = P.get('redshift', 0.0)
        self.ratio = P.get('ratio', 1.0); self.chikey = P.get('chi_pre', self.chif); assert P.get('settled_is_remnant'), f'{O}: not a settled-remnant run (rerun kerr_echo_pipeline.py)'   # settled-remnant runs are keyed by their own (M_f, chi_f): ratio = 1, chikey = chif (ratio/chi_pre exist only in legacy post-absorption runs)
        W0 = d['R_wall']*np.exp(-2j*self.kf*rs0)*d['sqrt_fin_over_fout']
        self.N1 = d['echo_psi4_spectrum_equalE']*(1 - d['R_in_SN']*W0)*np.exp(2j*self.kf*rs0)
        self.Efrac = P['E_RD_phys_Msun']/self.Mf; self.JE = prm['J_over_E_spectral']
        src = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); self.eta = src[0]*src[1]/(src[0] + src[1])**2; self.Dref = src[4]
        hp, hc = get_td_waveform(approximant='IMRPhenomT', mass1=src[0]*(1 + self.z), mass2=src[1]*(1 + self.z), spin1z=src[2], spin2z=src[3], distance=src[4],
                                 inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=P.get('f_lower', 20.0))
        self.sc = float(np.abs(hp.numpy() - 1j*hc.numpy()).max())
        g = json.load(open(f'{O}/reformed_cavity.json')); G = np.array(g['gain_boltzmann']); self.GM = np.array(g['M_grid']); st = g.get('gain_boltzmann_stats')      # statistics over the fine phase grid where stored
        self.gain = {k_: np.array(st[k_]) for k_ in ('min', 'max', 'median')} if st else {'min': G.min(1), 'max': G.max(1), 'median': np.median(G, 1)}
    def survivor(self, M_src):
        Mp = M_src*self.ratio; br = ec.backreaction_net(self.prm, Mp, self.chif, self.Efrac, self.JE, 1.0)   # M_src: remnant mass of the source; Mp: its settled mass
        return self.N1*np.exp(-2j*self.kf*ec.wall_rstar(Mp, self.chif))*ec.window(self.kf, br['kc'])*(-2/self.wf**2)
    def snr(self, H, M_det, D_L, det):
        return ec.snr(H, self.wf, M_det*self.ratio, D_L, *PS[det], 0.25, self.sc, self.Mf, D_ref=self.Dref)
    def G(self, M, st):
        return np.interp(np.log(np.clip(M, self.GM[0], self.GM[-1])), np.log(self.GM), self.gain[st])

TPL = sorted([Template(O) for O in TDEF], key=lambda t: t.chikey); CHI_T = np.array([t.chikey for t in TPL])
PLANE = next(t for t in TPL if t.name == ec.canonical_run_name(os.path.basename(A.plane.rstrip('/'))))
GM_, GZ_ = (5.0, 1e4), (1e-3, 3.0)
Ms = np.geomspace(*GM_, A.nm); zz = np.geomspace(*GZ_, A.nz); DLg = Planck18.luminosity_distance(zz).value
grid, itp = {}, {}
for det in DETS:
    for t in TPL:
        G = np.zeros((A.nz, A.nm))
        for j, M in enumerate(Ms):
            H = t.survivor(M) if ec.WALL_FRAME == 'source' else None
            for i in range(A.nz): G[i, j] = t.snr(H if H is not None else t.survivor(float(ec.wall_mass_from_source(M, zz[i]))), (1 + zz[i])*M, DLg[i], det)   # surface logarithm and k_c: detector-frame mass
        grid[(det, t.name)] = G; itp[(det, t.name)] = RegularGridInterpolator((np.log(zz), np.log(Ms)), np.log(np.maximum(G, 1e-30)), bounds_error=False, fill_value=None)

def rho(det, Mf, z, eta, chi, st='median'):
    """face-on overhead SNR; st = 'median'|'min'|'max' (re-formed, over phi0) or 'single' (one reflection)"""
    L = np.array([itp[(det, t.name)]([[np.log(z), np.log(Mf)]])[0] + np.log(eta/t.eta) + (0.0 if st == 'single' else np.log(t.G(ec.wall_mass_from_source(Mf, z), st))) for t in TPL])
    c = float(np.clip(chi, CHI_T[0], CHI_T[-1])); i = int(np.clip(np.searchsorted(CHI_T, c) - 1, 0, len(TPL) - 2)); w = (c - CHI_T[i])/(CHI_T[i + 1] - CHI_T[i])
    return float(np.exp((1 - w)*L[i] + w*L[i + 1]))

E = json.load(open(A.events)); EVS = E['events']
# published remnant spins for strongly precessing events whose chi_eff underestimates chi_f
CHI_PUB = {'GW231123_135430': (0.84, 'published (Abac et al. 2025, ApJL 993, L25)')}
out = []
for e in EVS:
    m1, m2, ce = e['m1'], e['m2'], e['chi_eff']; eta = m1*m2/(m1 + m2)**2
    chi = float(nr.bbh_final_spin_non_precessing_HBR2016(m1, m2, ce, ce, version='M3J4')); chi_src = 'aligned-spin HBR2016 from chi_eff'
    if e['name'] in CHI_PUB: chi, chi_src = CHI_PUB[e['name']]
    r = dict(name=e['name'], catalog=e['cat'], m1=m1, m2=m2, chi_eff=ce, chi_eff_missing=e.get('chi_eff_missing', False), z=e['z'], D_L_Mpc=e['DL'], M_f=e['Mf'], chi_f=chi, chi_f_source=chi_src,
             chi_f_clamped=bool(chi < CHI_T[0] or chi > CHI_T[-1]), far_per_yr=e['far'], network_snr=e['snr'])
    for det in DETS:
        k = det.replace(' ', '_').replace('+', 'plus')
        for st in ('median', 'min', 'max', 'single'): r[f'snr_{k}_{st}'] = rho(det, e['Mf'], e['z'], eta, chi, st)
    out.append(r)
out.sort(key=lambda r: -r['snr_Aplus_median'])
with open(f'{A.figdir}/gwtc_echo_snr.csv', 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(out[0])); wr.writeheader(); wr.writerows(out)
summ = dict(n_events=len(out), selection=E['selection'], source=E['source'], templates={t.name: t.chikey for t in TPL}, plane_template=PLANE.name, plane_chi_f=PLANE.chikey,
            above1={det: [r['name'] for r in out if r[f"snr_{det.replace(' ', '_').replace('+', 'plus')}_median"] > 1] for det in DETS},
            top10=[{k: r[k] for k in ('name', 'M_f', 'z', 'chi_f', 'chi_f_source', 'snr_aLIGO_O4_median', 'snr_aLIGO_design_median', 'snr_Aplus_median', 'snr_Aplus_min', 'snr_Aplus_max', 'snr_Aplus_single')} for r in out[:10]],
            n_above={det: {str(th): int(sum(r[f"snr_{det.replace(' ', '_').replace('+', 'plus')}_median"] > th for r in out)) for th in (0.1, 0.3, 1.0, 5.0, 8.0)} for det in DETS},
            above5={det: [dict(name=r['name'], M_f=r['M_f'], z=r['z'], chi_f=r['chi_f'], **{st: r[f"snr_{det.replace(' ', '_').replace('+', 'plus')}_{st}"] for st in ('median', 'min', 'max', 'single')})
                          for r in sorted(out, key=lambda r: -r[f"snr_{det.replace(' ', '_').replace('+', 'plus')}_median"]) if r[f"snr_{det.replace(' ', '_').replace('+', 'plus')}_max"] > 5] for det in ('ET-D', 'CE')},
            top5_3G={det: [dict(name=r['name'], M_f=r['M_f'], z=r['z'], chi_f=r['chi_f'], **{st: r[f"snr_{det}_{st}"] for st in ('median', 'min', 'max')}) for r in sorted(out, key=lambda r: -r[f'snr_{det}_median'])[:5]] for det in ('ET-D', 'CE')},
            max_median={det: max(r[f"snr_{det.replace(' ', '_').replace('+', 'plus')}_median"] for r in out) for det in DETS},
            excluded_ns=E.get('excluded_ns', []), chi_eff_missing=[r['name'] for r in out if r['chi_eff_missing']], catalogues=sorted({r['catalog'].split(' ')[0] for r in out}))
json.dump(summ, open(f'{A.figdir}/gwtc_echo_snr.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k in ('n_events', 'n_above', 'max_median')})); [print(d_, [(x['name'], round(x['median'], 2), round(x['min'], 2), round(x['max'], 2)) for x in v]) for d_, v in summ['top5_3G'].items()]

# ------------------------------------------------ figure
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False})
LEV = [0.01, 0.03, 0.1, 0.3, 1, 3, 8, 30, 100]
NAMES = {'aLIGO O4': 'LIGO Hanford-Livingston network, O4 (high)', 'aLIGO design': 'LIGO Hanford-Livingston network, design', 'A+': 'LIGO Hanford-Livingston network, A+'}
PDETS = ['aLIGO O4', 'A+']   # plotted panels (aLIGO design is still computed and written to the CSV/JSON)
fig, axs = plt.subplots(1, 2, figsize=(12.0, 5.0)); fig.subplots_adjust(wspace=0.28)
for ax, det, let in zip(axs, PDETS, 'ab'):
    k = det.replace(' ', '_').replace('+', 'plus')
    Gp = grid[(det, PLANE.name)]*PLANE.G(ec.wall_mass_from_source(Ms[None, :], zz[:, None]), 'median')
    cf = ax.contourf(Ms, zz, np.where(Gp > LEV[0], Gp, np.nan), levels=LEV + [1e3], norm=LogNorm(LEV[0], 1e3), cmap='viridis', alpha=0.85)
    ax.contour(Ms, zz, Gp, levels=[1], colors='w', linewidths=1.6); ax.contour(Ms, zz, Gp, levels=[8], colors='w', linewidths=0.8, linestyles='--')
    tg = next(t for t in TPL if t.name == 'GW231123'); Gg = grid[(det, tg.name)]*tg.G(ec.wall_mass_from_source(Ms[None, :], zz[:, None]), 'median')
    ax.contour(Ms, zz, Gg, levels=[1], colors='orange', linewidths=1.1, linestyles='--')
    lo = np.array([r[f'snr_{k}_median'] for r in out]); M_ = np.array([r['M_f'] for r in out]); z_ = np.array([r['z'] for r in out])
    sel = lo > 1
    sc_ = ax.scatter(M_[~sel], z_[~sel], s=16, c=np.maximum(lo[~sel], LEV[0]), cmap='viridis', norm=LogNorm(LEV[0], 1e3), edgecolors='k', linewidths=0.4, zorder=3)
    if sel.any(): ax.scatter(M_[sel], z_[sel], s=60, c='red', marker='*', edgecolors='k', linewidths=0.5, zorder=5)
    top = sorted(sorted(out, key=lambda r: -r[f'snr_{k}_median'])[:8], key=lambda r: -r['z'])
    for j, r in enumerate(top):
        hi = r[f'snr_{k}_median'] > 1
        ax.annotate(f"{r['name'].split('-')[0]}: {r[f'snr_{k}_median']:.2g}", (r['M_f'], r['z']), xytext=(0.985, 0.95 - 0.075*j), textcoords='axes fraction', ha='right', va='center',
                    fontsize=6, color='darkred' if hi else 'k', zorder=6, arrowprops=dict(arrowstyle='-', lw=0.5, color='0.25', shrinkA=0, shrinkB=2),
                    bbox=dict(boxstyle='round,pad=0.15', fc='w', ec='0.6', lw=0.3, alpha=0.85))
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(8, 1e3); ax.set_ylim(0.02, 1.5); ax.set_facecolor('0.92')
    ax.set_xlabel('source-frame remnant mass $M_f^{\\rm src}$ [$M_\\odot$]'); ax.set_ylabel('redshift $z$')
    ax.set_title(f"{NAMES[det]}\n{sel.sum()} of {len(out)} confident BBHs with echo SNR$_{{\\rm fo}}>1$ (loudest {lo.max():.2g})", loc='left')
    ax.text(-0.1, 1.04, let, transform=ax.transAxes, fontweight='bold', fontsize=10)
    ax.plot([], [], 'w-', lw=1.6, label=f'SNR 1, colour plane ($\\chi_f={PLANE.chikey:.2f}$)'); ax.plot([], [], 'w--', lw=0.8, label='SNR 8, same')
    ax.plot([], [], '--', color='orange', lw=1.1, label=f'SNR 1, $\\chi_f={tg.chikey:.2f}$')
    ax.scatter([], [], s=16, c='0.6', edgecolors='k', linewidths=0.4, label='confident BBH, own $\\chi_f$ and $\\eta$ (fill: its echo SNR)'); ax.scatter([], [], s=60, c='red', marker='*', edgecolors='k', linewidths=0.5, label='SNR$_{\\rm fo}>1$ (none)' if not sel.any() else 'SNR$_{\\rm fo}>1$')
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', ncol=3, fontsize=7, frameon=True, facecolor='0.35', framealpha=0.9, labelcolor='w', bbox_to_anchor=(0.45, -0.10))
cb = fig.colorbar(cf, ax=axs, shrink=0.85, pad=0.02, ticks=LEV); cb.ax.set_yticklabels([f'{v:g}' for v in LEV])
cb.set_label(f'face-on echo SNR, re-formed Boltzmann (median $\\phi_0$), $\\chi_f={PLANE.chikey:.2f}$, $\\eta=\\eta_T$')
fig.savefig(f'{A.figdir}/fig_gwtc_waterfall_2G.png', dpi=200, bbox_inches='tight'); plt.close(fig)
print('->', f'{A.figdir}/fig_gwtc_waterfall_2G.png')
