#!/usr/bin/env python
"""Expected numbers of backreaction-filtered echoes (Boltzmann reflectivity) with SNR > 8 (key rates) and SNR > 5 (key rates_by_threshold) per detector, from astrophysical populations,
with the remnant spin of every source taken into account, and the combined waterfall + population figure.

Templates: full-pipeline runs (runs/V0, runs/GW231123, runs/T_chi*) at different remnant spins chi_f.  For each template the survivor spectrum is
rescaled in mass (surface logarithm and k_c follow the detector-frame mass (1+z) M_f, echo_common.wall_mass_from_source), redshifted and scaled by eta/eta_T (ringdown amplitude ~ eta);
a source of remnant spin chi_f gets ln(SNR) interpolated linearly in chi_f between the two neighbouring templates (clamped outside the grid).
Packet normalisation (pipeline): gross absorbed energy int |dE_H/dw| dw = eps_E E_RD, eps_E = 1.
Populations
  * stellar BBH: the LVK Default BBH model of GWTC-5.0 (arXiv:2605.27226; hyperposterior samples from Zenodo 10.5281/zenodo.20292639, see
    extract_gwtc_hyper.py and gwtc_bbh_model.py): Broken Power Law + 2 Peaks primary mass up to 300 Msun, power-law mass ratio, R(z) ~ (1+z)^kappa up to z = 1.5
    (constant comoving rate beyond), marginalised over the hyperposterior (expectation and 5-95% interval of every count); truncated-Gaussian spin magnitudes and Gaussian + isotropic
    tilts at the posterior medians of their hyperparameters.  The model contains the GW190521-like and GW231123-like binaries;
  * cross-checks only (not added to the totals): GW190521-like binaries, constant comoving rate 0.13 (0.02-0.43) Gpc^-3 yr^-1, m1 = 85, m2 = 66 Msun, chi_f = 0.72;
    GW231123-like binaries: constant comoving rate 0.08 (0.01-0.27) Gpc^-3 yr^-1 (LVK single-event estimate), m1 = 137, m2 = 103 Msun, chi_f = 0.84;
  * massive BH binaries: Klein et al. (2016) pop3 / Q3_nodelays / Q3_delays (ten 5-yr realisations each, GWToolbox, Zenodo 17962656):
    columns z, m1, m2 (source frame), spin magnitudes a1, a2, tilts theta1, theta2 [rad], phi12 [rad], ...;
    and weighted catalogues of Barausse et al. (2023, PRD 108, 103034; --wcat NAME=FILE.npz from prepare_barausse23.py), by default the PTA-calibrated
    model HS-nod-SN-high-accr: every entry carries its rate per year, the expected numbers are weighted sums (no realisation scatter), the remnant mass is the
    catalogue's m_fin.  The massive-BH sources use their own template grid (--templates-mbh: the generic templates T_chi*, without the GW150914-like and
    GW231123-like runs) and, with --fixed-spin, the template --ref-mbh.
  chi_f of every source from the precessing HBR2016 fit (Hofmann, Barausse & Rezzolla 2016; lalinference.imrtgr.nrutils).
Orientation: ET-D, CE = random sky/polarisation/inclination for one L-shaped interferometer; LIGO (design, A+) = the same for the Hanford-Livingston network
(echo_common.hl_network: both detectors, quadrature sum, relative to the optimal network SNR); space = inclination only (sky/pol-averaged PSDs).
Re-formed surface (--reformed): each template's Boltzmann gain G(M, phi0) from its reformed_cavity.json (statistic --gain-stat over phi0)."""
import os, sys, json, glob, argparse, warnings
import numpy as np
warnings.filterwarnings('ignore')
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
from pycbc.waveform import get_td_waveform
from astropy.cosmology import Planck18, z_at_value
import astropy.units as u_
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import truncnorm
from lalinference.imrtgr import nrutils as nr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
TDEF = ['../runs/T_chi0p40', '../runs/T_chi0p55', '../runs/T_chi0p65', '../runs/V0', '../runs/T_chi0p78', '../runs/T_chi0p795', '../runs/T_chi0p81', '../runs/T_chi0p825', '../runs/GW231123', '../runs/T_chi0p90', '../runs/T_chi0p95']   # post-absorption evaluations (default); the pre-absorption runs are [../runs/T_chi0p40, ../runs/T_chi0p55, ../runs/T_chi0p65, ../runs/V0, ../runs/T_chi0p78, ../runs/GW231123, ../runs/T_chi0p90, ../runs/T_chi0p95]
# chi_f = 0.975 template dropped: its near-extremal barrier reflection violates flux conservation by ~8% in the escape band (reformed_cavity.py panel d)
TDEF_MBH = ['../runs/T_chi0p40', '../runs/T_chi0p55', '../runs/T_chi0p65', '../runs/T_chi0p73', '../runs/T_chi0p78', '../runs/T_chi0p795', '../runs/T_chi0p81', '../runs/T_chi0p825', '../runs/T_chi0p84', '../runs/T_chi0p90', '../runs/T_chi0p95']   # massive-BH catalogues: generic templates only (65 Msun, q = 0.8, aligned spins tuned to chi_f; launch_batch.py A and M); the GW150914-like and GW231123-like runs are not used for them
ap = argparse.ArgumentParser(); ap.add_argument('--templates', nargs='+', default=TDEF); ap.add_argument('--ref-ground', default='../runs/V0'); ap.add_argument('--ref-space', default='../runs/T_chi0p90')
ap.add_argument('--figdir', default='../runs/V0/figs'); ap.add_argument('--popdir', default='../populations/klein16')
ap.add_argument('--nm', type=int, default=64); ap.add_argument('--nz', type=int, default=56); ap.add_argument('--seed', type=int, default=20261108); ap.add_argument('--nspin', type=int, default=200)
ap.add_argument('--reformed', action='store_true', help='re-formed surface: multiply by each template gain G(M, phi0)')
ap.add_argument('--gain-stat', default='median', choices=['min', 'max', 'median'])
ap.add_argument('--amp-scale', type=float, default=1.0, help='multiply every SNR (e.g. post-absorption background bracket, filter-width bracket)')
ap.add_argument('--thresholds', type=float, nargs='+', default=[8.0, 5.0], help='SNR thresholds of the expected numbers; 8 is always computed (key rates), the others go to rates_by_threshold')
ap.add_argument('--bbh-hyper', default='../populations/gwtc5/default_bbh_hyperposterior.npz', help='hyperposterior samples of the LVK Default BBH model (extract_gwtc_hyper.py)')
ap.add_argument('--bbh-tag', default='GWTC-5.0', help='catalogue label of the hyperposterior (figure labels)')
ap.add_argument('--nhyper', type=int, default=400, help='number of hyperposterior samples used for the stellar-mass BBH population')
ap.add_argument('--loudest', action='store_true', help='also compute the SNR exceeded by one expected source in the mission (key loudest)')
ap.add_argument('--fixed-spin', action='store_true', help='ignore the source spins: every stellar-mass source uses the --ref-ground template and every massive-BH source the --ref-mbh template')
ap.add_argument('--templates-mbh', nargs='+', default=TDEF_MBH, help='spin-template grid of the massive-black-hole catalogues')
ap.add_argument('--ref-mbh', default='../runs/T_chi0p73', help='template of the massive-BH catalogues in --fixed-spin mode')
ap.add_argument('--wcat', nargs='*', default=['HS_nod_SN_high_accr=../populations/barausse23/HS-nod-SN-high-accr.npz'], help='weighted massive-BH catalogues NAME=FILE.npz (Barausse et al. 2023; prepare_barausse23.py)')
ap.add_argument('--heavy-m1', type=float, default=0.0, help='variant: stellar-mass binaries with primary mass above this value [Msun] take the remnant spin --heavy-chi instead of the Default-model spins (0: off)')
ap.add_argument('--heavy-chi', type=float, default=0.84, help='remnant spin of the binaries above --heavy-m1 (snapped to the nearest template of the grid; 0.84: the GW231123-like run)')
ap.add_argument('--catalogues-only', action='store_true', help='only the massive-BH catalogue counts, loudest signals and reach (no stellar-mass population, no figure)')
ap.add_argument('--phase-sets', nargs=2, default=None, metavar=('MIN_DIR', 'MAX_DIR'), help='also write population_rates.json files with the smallest and the largest count over a surface phase common to all sources (same structure as the main file)')
A = ap.parse_args(); FIG = A.figdir; os.makedirs(FIG, exist_ok=True); rng = np.random.default_rng(A.seed)
FCUT = {'DECIGO': 0.2}                       # usable-band scenario [Hz]: catalogue signals whose line m Omega_H/(2 pi (1+z)) lies above this frequency (white-dwarf foreground below; Yagi & Seto 2011, Sec. II)
PS = ec.all_psds(HERE); MSUN_S = 4.925491025543576e-06

class Template:
    """survivor of one pipeline run, rescaled in mass; SNR normalisation from the run's own IMR peak strain at its own distance"""
    def __init__(self, O):
        d = np.load(f'{O}/echo_spectra.npz'); self.prm = prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
        self.name = ec.canonical_run_name(os.path.basename(O.rstrip('/'))); self.wf = d['omega']; self.kf = d['k']
        self.Mf, self.chif, rs0 = prm['M_f_Msun'], prm['chi_f'], prm['rstar_wall_M']; self.z = P.get('redshift', 0.0)
        self.ratio = P.get('ratio', 1.0); self.chikey = P.get('chi_pre', self.chif); assert P.get('settled_is_remnant'), f'{O}: not a settled-remnant run (rerun kerr_echo_pipeline.py)'   # settled-remnant runs are keyed by their own (M_f, chi_f): ratio = 1, chikey = chif (ratio/chi_pre exist only in legacy post-absorption runs)
        W0 = d['R_wall']*np.exp(-2j*self.kf*rs0)*d['sqrt_fin_over_fout']
        self.N1 = d['echo_psi4_spectrum_equalE']*(1 - d['R_in_SN']*W0)*np.exp(2j*self.kf*rs0)   # first reflection with the wall delay removed (normalisation and taper included)
        self.Efrac = P['E_RD_phys_Msun']/self.Mf; self.JE = prm['J_over_E_spectral']
        src = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); self.src = src; self.eta = src[0]*src[1]/(src[0] + src[1])**2; self.Dref = src[4]
        hp, hc = get_td_waveform(approximant='IMRPhenomT', mass1=src[0]*(1 + self.z), mass2=src[1]*(1 + self.z), spin1z=src[2], spin2z=src[3], distance=src[4],
                                 inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=P.get('f_lower', 20.0))
        self.sc = float(np.abs(hp.numpy() - 1j*hc.numpy()).max())
        self.gain = None
        gp = f'{O}/reformed_cavity.json'
        if A.reformed:
            g = json.load(open(gp)); G = np.array(g['gain_boltzmann']); self.GM = np.array(g['M_grid']); self.Gtab = G; self.phi0 = np.array(g['phi0'])   # G(M, phi0) on the phase grid of reformed_cavity.py
            st = g.get('gain_boltzmann_stats'); self.gstat = {k_: np.array(st[k_]) for k_ in ('min', 'median', 'max')} if st else {'min': G.min(1), 'max': G.max(1), 'median': np.median(G, 1)}
            self.gain = self.gstat[A.gain_stat]                  # statistic over phi0 at each mass: single-source quantities (reach, reference events, colour planes) and the cross-check counts
    def survivor(self, M_src):
        Mp = M_src*self.ratio; br = ec.backreaction_net(self.prm, Mp, self.chif, self.Efrac, self.JE, 1.0)   # M_src: mass of the remnant that sets the surface logarithm and k_c (echo_common.wall_mass_from_source); Mp: its settled mass
        return self.N1*np.exp(-2j*self.kf*ec.wall_rstar(Mp, self.chif))*ec.window(self.kf, br['kc'])*(-2/self.wf**2)
    def snr(self, H, M_det, D_L, det):
        return ec.snr(H, self.wf, M_det*self.ratio, D_L, *PS[det], 0.5 if det in ec.SPACE else 0.25, self.sc, self.Mf, D_ref=self.Dref)
    def G(self, M):
        if self.gain is None: return np.ones_like(np.asarray(M, float))
        return np.interp(np.log(np.clip(M*self.ratio, self.GM[0], self.GM[-1])), np.log(self.GM), self.gain)
_TCACHE = {}
def T_(O):
    k = os.path.normpath(O)
    if k not in _TCACHE: _TCACHE[k] = Template(O)
    return _TCACHE[k]
TPL = [T_(O) for O in A.templates]; TPL.sort(key=lambda t: t.chikey); CHI_T = np.array([t.chikey for t in TPL])
assert np.all(np.diff(CHI_T) > 0), 'template remnant spins must be distinct'
TPLM = [T_(O) for O in A.templates_mbh]; TPLM.sort(key=lambda t: t.chikey); CHI_TM = np.array([t.chikey for t in TPLM]); assert np.all(np.diff(CHI_TM) > 0)   # template grid of the massive-BH catalogues
REF = {'ground': T_(A.ref_ground), 'space': T_(A.ref_space), 'mbh': T_(A.ref_mbh)}; ALLT = list({t.name: t for t in TPL + TPLM + list(REF.values())}.values())
print('templates remnant chi_f (settled chi):', [(t.name, round(t.chikey, 4), round(t.chif, 4)) for t in TPL]); print('massive-BH templates:', [(t.name, round(t.chikey, 4)) for t in TPLM])
def remnant(m1, m2):
    Mt = m1 + m2; eta = m1*m2/Mt**2; return Mt*(1 - 0.048*(4*eta)**2), eta

# ------------------------------------------------ SNR grids (face-on, overhead, eta = eta_T) on wide (M_f, z) ranges, one per template
DETS = ['ET-D', 'CE', 'LISA', 'Taiji', 'TianQin', 'DECIGO', 'aLIGO design', 'A+']; GRD = {'ET-D', 'CE', 'aLIGO design', 'A+'}; SPC = ('LISA', 'Taiji', 'TianQin', 'DECIGO')
GRID_M = {**{dd: (2.0, 2e4) for dd in GRD}, **{dd: (2.0, 3e9) for dd in SPC}}
GRID_Z = {**{dd: (1e-4, 4.0) for dd in GRD}, **{dd: (1e-4, 21.0) for dd in SPC}}
def make_grid(t, det):
    Ms = np.geomspace(*GRID_M[det], A.nm); zz = np.geomspace(*GRID_Z[det], A.nz); DL = Planck18.luminosity_distance(zz).value; G = np.zeros((A.nz, A.nm))
    for j, Msrc in enumerate(Ms):
        H = t.survivor(Msrc) if ec.WALL_FRAME == 'source' else None
        for i in range(A.nz): G[i, j] = t.snr(H if H is not None else t.survivor(float(ec.wall_mass_from_source(Msrc, zz[i]))), (1 + zz[i])*Msrc, DL[i], det)   # surface logarithm and k_c: detector-frame mass
    return Ms, zz, G
grids, interp = {}, {}
for det in DETS:
    for t in ALLT:
        if (det, t.name) in grids: continue
        Ms, zz, G = make_grid(t, det); grids[(det, t.name)] = (Ms, zz, G)
        interp[(det, t.name)] = RegularGridInterpolator((np.log(zz), np.log(Ms)), np.log(np.maximum(G, 1e-30)), bounds_error=False, fill_value=None)
def logrho_T(t, det, Mf_, z_, eta_, gain=True):
    lo, hi = GRID_M[det]
    v = interp[(det, t.name)](np.stack([np.log(np.clip(z_, *GRID_Z[det])), np.log(np.clip(Mf_, lo, hi))], -1))
    return v + np.log(np.asarray(eta_)/t.eta) + (np.log(t.G(ec.wall_mass_from_source(Mf_, z_))) if gain else 0.0) + np.log(A.amp_scale)
def rho_opt(det, Mf_, z_, eta_, chi_, mbh=False, gain=True):
    """face-on overhead SNR of sources (M_f source frame, z, eta, chi_f); ln SNR linear in chi_f between neighbouring templates"""
    Mf_ = np.atleast_1d(np.asarray(Mf_, float)); z_ = np.broadcast_to(np.asarray(z_, float), Mf_.shape); eta_ = np.broadcast_to(np.asarray(eta_, float), Mf_.shape)
    chi_ = np.broadcast_to(np.asarray(chi_, float), Mf_.shape); lo, hi = GRID_M[det]; ok = (Mf_ >= lo) & (Mf_ <= hi)
    tpl, cht = (TPLM, CHI_TM) if mbh else (TPL, CHI_T)          # mbh: sources of the massive-BH catalogues (generic template grid)
    if A.fixed_spin: return np.where(ok, np.exp(logrho_T(REF['mbh' if mbh else 'ground'], det, Mf_, z_, eta_, gain)), 0.0)
    L = np.stack([logrho_T(t, det, Mf_, z_, eta_, gain) for t in tpl])
    c = np.clip(chi_, cht[0], cht[-1]); i = np.clip(np.searchsorted(cht, c) - 1, 0, len(tpl) - 2); w = (c - cht[i])/(cht[i + 1] - cht[i])
    ar = np.arange(Mf_.size); Lr = (1 - w.ravel())*L[i.ravel(), ar] + w.ravel()*L[i.ravel() + 1, ar]
    return np.where(ok, np.exp(Lr.reshape(Mf_.shape)), 0.0)

# ------------------------------------------------ orientation factors w <= 1 (face-on overhead = 1)
NOR = 200000
c = rng.uniform(-1, 1, NOR); th = np.arccos(rng.uniform(-1, 1, NOR)); ph = rng.uniform(0, 2*np.pi, NOR); ps = rng.uniform(0, np.pi, NOR)
Fp = 0.5*(1 + np.cos(th)**2)*np.cos(2*ph)*np.cos(2*ps) - np.cos(th)*np.sin(2*ph)*np.sin(2*ps)
Fx = 0.5*(1 + np.cos(th)**2)*np.cos(2*ph)*np.sin(2*ps) + np.cos(th)*np.sin(2*ph)*np.cos(2*ps)
W = {'ground': np.sort(np.sqrt(Fp**2*((1 + c**2)/2)**2 + Fx**2*c**2)), 'space': np.sort(np.sqrt((((1 + c**2)/2)**2 + c**2)/2)), 'hl': ec.hl_network()['samples']}
def pdet(rho, kind, thr=8.0):
    """probability that a source with face-on-overhead SNR rho has SNR > thr after orientation averaging"""
    rho = np.asarray(rho, float); x = np.where(rho > 0, thr/np.maximum(rho, 1e-300), np.inf)
    return 1.0 - np.searchsorted(W[kind], x)/W[kind].size
KIND = {dd: ('ground' if dd in GRD else 'space') for dd in DETS}; ORI = {dd: ('hl' if dd in ec.LIGO else KIND[dd]) for dd in DETS}   # orientation distribution: Hanford-Livingston network for the LIGO entries
TOBS = {'ET-D': 10.0, 'CE': 10.0, 'LISA': 4.0, 'Taiji': 4.0, 'TianQin': 2.5, 'DECIGO': 4.0, 'aLIGO design': 10.0, 'A+': 10.0}   # years of data (Taiji: 4 yr, as for LISA; its confusion fit is the 4-yr one)
TNOTE_TEX = {'aLIGO design': '10 yr', 'A+': '10 yr', 'ET-D': '10 yr', 'CE': '10 yr', 'LISA': '4 yr', 'Taiji': '4 yr', 'TianQin': '5 yr $\\times$ 50%', 'DECIGO': '4 yr'}

# ------------------------------------------------ stellar-mass BBH population: LVK Default BBH model (GWTC-5.0 by default), gwtc_bbh_model.py
# Broken Power Law + 2 Peaks primary mass up to 300 Msun, power-law mass ratio, truncated-Gaussian spin magnitudes, Gaussian + isotropic tilts,
# R(z) ~ (1+z)^kappa.  Masses, rate and redshift evolution are marginalised over NH hyperposterior samples (posterior-predictive expectation
# and 5-95% interval of every count); the spin hyperparameters are held at their posterior medians (common spin draws for every mass cell).
import gwtc_bbh_model as gm
_hf = np.load(A.bbh_hyper); HP = {k: np.asarray(_hf[k], float) for k in gm.KEYS}; HMED = gm.median(HP)
SPIN = {k: HMED[k] for k in ('mu_chi', 'sigma_chi', 'xi_spin', 'mu_spin', 'sigma_spin')}
def draw_spins(n):
    tn = lambda lo, hi, mu, sg: truncnorm.rvs((lo - mu)/sg, (hi - mu)/sg, loc=mu, scale=sg, size=n, random_state=rng)
    a1 = tn(0.0, 1.0, SPIN['mu_chi'], SPIN['sigma_chi']); a2 = tn(0.0, 1.0, SPIN['mu_chi'], SPIN['sigma_chi'])
    aligned = rng.uniform(size=n) < SPIN['xi_spin']          # mixture component chosen once per BINARY (both tilts follow it)
    def ct(): return np.arccos(np.where(aligned, tn(-1.0, 1.0, SPIN['mu_spin'], SPIN['sigma_spin']), rng.uniform(-1, 1, n)))
    return a1, a2, ct(), ct(), rng.uniform(0, 2*np.pi, n)
SPS = draw_spins(A.nspin)                                    # common spin draws for every mass cell
def chi_f_spins(q):                                          # (len(q), nspin) remnant spins, HBR2016 precessing fit
    q = np.atleast_1d(q)[:, None]; one = np.ones_like(q)
    return nr.bbh_final_spin_precessing_HBR2016(one*np.ones(A.nspin), q*np.ones(A.nspin), *(s[None, :]*one for s in SPS))
m1g = np.geomspace(3.0, 300.0, 260); qg = np.linspace(0.02, 1.0, 80)
M1, Q = np.meshgrid(m1g, qg, indexing='ij'); M2 = M1*Q
_ns = len(HP['rate']); NH = min(A.nhyper, _ns); HIDX = np.sort(np.random.default_rng(20261122).choice(_ns, NH, replace=False))
_cell = (gm._trapw(m1g)[:, None]*gm._trapw(qg)[None, :]).ravel()
WH = np.stack([gm.p_m1q(m1g, qg, gm.sample(HP, i)).ravel()*_cell*HP['rate'][i] for i in HIDX], -1)    # (n1*nq, NH): merger rate at z = 0 in each (m1, q) cell [Gpc^-3 yr^-1]
KH = HP['lamb'][HIDX]; ZFREEZE = 1.5                        # the power-law evolution is used up to z = 1.5 (the range probed by the catalogue); the comoving rate is held constant beyond
def zfac(z): return (1 + min(float(z), ZFREEZE))**KH        # (NH,) redshift factor of every hyperposterior sample
def cellrate(z): return (WH @ zfac(z))/NH                   # posterior-predictive merger rate in each (m1, q) cell at redshift z [Gpc^-3 yr^-1]
_m1c = np.repeat(m1g, len(qg)); RHEAVY = {f'{mc}': (lambda v: dict(mean=float(v.mean()), lo=float(np.percentile(v, 5)), median=float(np.median(v)), hi=float(np.percentile(v, 95))))(WH[_m1c > mc].sum(0)*1.2**KH) for mc in (60, 80, 100, 150, 200)}   # merger rate at z = 0.2 of binaries with m1 above mc
_R02s = HP['rate']*1.2**HP['lamb']; R02 = {'median': float(np.median(_R02s)), 'lo': float(np.percentile(_R02s, 5)), 'hi': float(np.percentile(_R02s, 95)), 'mean': float(_R02s.mean())}
_c02 = cellrate(0.2); pm = (_c02/_cell).reshape(M1.shape); pm /= np.trapezoid(np.trapezoid(pm, qg, axis=1), m1g)   # posterior-predictive p(m1, q) at z = 0.2 (display samples)
MF_BBH, ETA_BBH = remnant(M1, M2)
CHI_Q = chi_f_spins(qg)                                      # (nq, nspin)
CHI_BBH = np.ascontiguousarray(np.broadcast_to(CHI_Q[None, :, :], M1.shape + (A.nspin,)))
HEAVY = None
if A.heavy_m1 > 0:                                           # variant: binaries with m1 above --heavy-m1 spin like the --heavy-chi template (GW231123), the others keep the Default-model spins
    _hc = float(CHI_T[np.argmin(np.abs(CHI_T - A.heavy_chi))]); assert abs(_hc - A.heavy_chi) < 0.005, 'no template at --heavy-chi'
    CHI_BBH[m1g > A.heavy_m1] = _hc; HEAVY = dict(m1_min=A.heavy_m1, chi_f=_hc, cells=int((m1g > A.heavy_m1).sum()))
zg = np.geomspace(1e-4, 4.0, 300); dVdz = Planck18.differential_comoving_volume(zg).to(u_.Gpc**3/u_.sr).value*4*np.pi
Rz_shape = np.array([cellrate(z).sum() for z in zg])/_c02.sum()          # posterior-predictive rate evolution relative to z = 0.2 (display samples, totals)
_IW = {}
def rho_spin(det, Mf_, z_, eta_, chis, gain=True):
    """face-on overhead SNR for the spin draws chis (n1, nq, nspin) of each (m1, q) cell; the template SNRs are evaluated once per cell"""
    lo, hi = GRID_M[det]; ok = ((Mf_ >= lo) & (Mf_ <= hi))[..., None]
    if A.fixed_spin:
        r = np.where(ok[..., 0], np.exp(logrho_T(REF['ground'], det, Mf_.ravel(), np.full(Mf_.size, z_), eta_.ravel(), gain).reshape(Mf_.shape)), 0.0)[..., None]*np.ones(chis.shape)
    else:
        L = np.stack([logrho_T(t, det, Mf_.ravel(), np.full(Mf_.size, z_), eta_.ravel(), gain).reshape(Mf_.shape) for t in TPL], -1)     # (n1, nq, nT)
        if id(chis) not in _IW:                  # template interval and weight of every spin draw (the same arrays at every redshift)
            cc = np.clip(chis, CHI_T[0], CHI_T[-1]); i = np.clip(np.searchsorted(CHI_T, cc) - 1, 0, len(TPL) - 2); _IW[id(chis)] = (chis, i, (cc - CHI_T[i])/(CHI_T[i + 1] - CHI_T[i]))
        _, i, w = _IW[id(chis)]
        r = np.where(ok, np.exp((1 - w)*np.take_along_axis(L, i, -1) + w*np.take_along_axis(L, i + 1, -1)), 0.0)
    return r
def pdet_spin_avg(det, Mf_, z_, eta_, chis, thr=8.0):
    """P_det averaged over the spin draws of each (m1, q) cell, and the SNRs"""
    r = rho_spin(det, Mf_, z_, eta_, chis); return pdet(r, ORI[det], thr).mean(-1), r
def _wq(x, w, qs=(0.05, 0.5, 0.95)):
    o = np.argsort(x); c = np.cumsum(w[o]); return [float(x[o][min(np.searchsorted(c, q*c[-1]), len(x) - 1)]) for q in qs]
def bbh_rate(det, thr=8.0):
    """signals per year with SNR > thr from the stellar-mass BBH population: one value per hyperposterior sample (NH,), the posterior-predictive dN/dz,
    and the origin of the signals (detection-weighted masses and redshifts)"""
    Nh = np.zeros(NH); dNdz = np.zeros_like(zg); Nmq = np.zeros(M1.size); wz = np.gradient(zg)*0; d = np.diff(zg); wz[:-1] += d/2; wz[1:] += d/2
    for k, z in enumerate(zg):
        rmax = max(np.exp(logrho_T(t, det, MF_BBH.ravel(), np.full(MF_BBH.size, z), ETA_BBH.ravel())).max() for t in TPL)
        if rmax < thr: continue
        pf = pdet_spin_avg(det, MF_BBH, z, ETA_BBH, CHI_BBH, thr)[0].ravel(); zf = zfac(z); c = dVdz[k]/(1 + z)
        nh = (pf @ WH)*zf*c; Nh += nh*wz[k]; dNdz[k] = nh.mean(); Nmq += pf*((WH @ zf)/NH)*c*wz[k]
    org = None
    if Nmq.sum() > 0:
        tot = Nmq.sum(); m1f, m2f, mff = M1.ravel(), M2.ravel(), MF_BBH.ravel(); wzz = dNdz*wz
        org = dict(M_f=_wq(mff, Nmq), m1=_wq(m1f, Nmq), M_tot=_wq(m1f + m2f, Nmq), z=_wq(zg, wzz), share_m1_gt_100=float(Nmq[m1f > 100].sum()/tot), share_m1_gt_80=float(Nmq[m1f > 80].sum()/tot),
                   share_m1_gt_60=float(Nmq[m1f > 60].sum()/tot), share_m1_gt_150=float(Nmq[m1f > 150].sum()/tot), share_m1_gt_200=float(Nmq[m1f > 200].sum()/tot), share_Mtot_gt_150=float(Nmq[m1f + m2f > 150].sum()/tot), share_Mtot_gt_200=float(Nmq[m1f + m2f > 200].sum()/tot), share_z_gt_1=float(wzz[zg > 1].sum()/wzz.sum()))
    return Nh, dNdz, org
def fixed_rate(det, m1, m2, chis, Rconst=1.0, thr=8.0):
    Mf_, eta = remnant(np.array(m1, float), np.array(m2, float)); chis = np.atleast_1d(chis)
    p = np.mean([pdet(rho_opt(det, np.full(zg.size, Mf_), zg, np.full(zg.size, eta), np.full(zg.size, cs)), ORI[det], thr) for cs in chis], axis=0)
    return float(Rconst*np.trapezoid(dVdz/(1 + zg)*p, zg))
Ntot_bbh_yr = float(np.trapezoid(_c02.sum()*Rz_shape*dVdz/(1 + zg), zg)); Ntot_bbh_yr_z1 = float(np.trapezoid((_c02.sum()*Rz_shape*dVdz/(1 + zg))[zg <= 1], zg[zg <= 1]))
CHI_190521 = 0.72
R_190521 = [0.13, 0.02, 0.43]                               # Gpc^-3 yr^-1 (median, lower, upper), GW190521 single-event rate
GW231123_LIKE = dict(m1=137.0, m2=103.0, chi_f=0.84, R=[0.08, 0.01, 0.27])   # LVK single-event rate 0.08 (+0.19, -0.07) Gpc^-3 yr^-1, constant in comoving volume (arXiv:2507.08219, Sec. 6.1)

# ------------------------------------------------ MBHB catalogues (remnant spins from the catalogue spins and tilts)
MODELS = {'pop3': 'pop3', 'Q3_nodelays': 'Q3_nodelays', 'Q3_delays': 'Q3_delays'}          # Klein et al. (2016): ten Monte Carlo realisations of 5 yr each (GWToolbox)
CAT = {mo: [np.loadtxt(f) for f in sorted(glob.glob(f'{A.popdir}/{mo}__*.out'))] for mo in MODELS}
assert all(len(v) == 10 for v in CAT.values()), {k: len(v) for k, v in CAT.items()}
def cat_chi(D): return nr.bbh_final_spin_precessing_HBR2016(D[:, 1], D[:, 2], D[:, 3], D[:, 4], D[:, 5], D[:, 6], D[:, 7])
CHI_CAT = {mo: [cat_chi(D) for D in CAT[mo]] for mo in MODELS}
# weighted catalogues (Barausse et al. 2023, prepare_barausse23.py): every entry of the model's merger trees with its rate per year; expected numbers are weighted sums.
# Remnant mass: the catalogue's own m_fin; remnant spin: HBR2016 precessing fit from the catalogue spins and angles, as for the Klein et al. catalogues.
WCAT = {}
for _spec in A.wcat:
    _nm, _path = _spec.split('=', 1)
    if not os.path.exists(_path): print(f'weighted catalogue {_nm}: {_path} not found, skipped'); continue
    _d = np.load(_path); _m1, _m2 = _d['m1'].astype(float), _d['m2'].astype(float)
    WCAT[_nm] = dict(z=_d['z'].astype(float), Mf=_d['m_fin'].astype(float), eta=_m1*_m2/(_m1 + _m2)**2, chi=_d['chi_f'].astype(float), rate=_d['rate_per_yr'].astype(float),
                     source_file=str(_d['source_file']), source_md5=str(_d['source_md5']))
ALLM = list(MODELS) + list(WCAT)
def cat_chunks(mo):
    """(M_f, z, eta, chi_f, rate per year of every entry) for each realisation of a Klein+16 model (weight 1/5 yr per event) or for the one weighted catalogue"""
    if mo in WCAT: w = WCAT[mo]; yield w['Mf'], w['z'], w['eta'], w['chi'], w['rate']
    else:
        for D, ch in zip(CAT[mo], CHI_CAT[mo]): Mf_, eta = remnant(D[:, 1], D[:, 2]); yield Mf_, D[:, 0], eta, ch, np.full(len(ch), 1.0/5.0)
def _wpct(x, w, qs): o = np.argsort(x); c = np.cumsum(w[o]); return [float(x[o][min(np.searchsorted(c, q*c[-1]), len(x) - 1)]) for q in qs]
def f_line(Mf_, z_, chi_):
    """observed frequency [Hz] of the echo line, m Omega_H/(2 pi) of the remnant redshifted by 1+z (spin limited to the template range, as in the SNR)"""
    c = np.clip(chi_, CHI_TM[0], CHI_TM[-1]); return c/(1 + np.sqrt(1 - c**2))/(2*np.pi*np.asarray(Mf_, float)*(1 + np.asarray(z_, float))*MSUN_S)
def cat_eval(det, mo, thr=8.0, fmin=None):
    per, Mv, zv, wv, cv, clampv = [], [], [], [], [], []
    for Mf_, z_, eta, ch, wt in cat_chunks(mo):
        w = pdet(rho_opt(det, Mf_, z_, eta, ch, mbh=True), ORI[det], thr)*wt
        if fmin is not None: w = w*(f_line(Mf_, z_, ch) >= fmin)
        per.append(float(w.sum()))
        k = w > 0; Mv.append(Mf_[k]); zv.append(z_[k]); wv.append(w[k]); cv.append(ch[k]); clampv.append(((ch < CHI_TM[0]) | (ch > CHI_TM[-1]))[k])
    per = np.array(per); Mv, zv, wv, cv, clampv = map(np.concatenate, (Mv, zv, wv, cv, clampv))
    q = None
    if wv.size: q = dict(M_f=_wpct(Mv, wv, (0.05, 0.5, 0.95)), z=_wpct(zv, wv, (0.05, 0.5, 0.95)), chi_f=_wpct(cv, wv, (0.05, 0.5, 0.95)), clamped_share=float(wv[clampv].sum()/wv.sum()))
    return per, q
def cat_meta(mo):
    """mergers per year, quantiles of chi_f (5, 25, 50, 75, 95%) and share of sources outside the template range (rate-weighted for the weighted catalogues)"""
    if mo in WCAT: w = WCAT[mo]; ch, wt = w['chi'], w['rate']; return float(wt.sum()), _wpct(ch, wt, (0.05, 0.25, 0.5, 0.75, 0.95)), float(wt[(ch < CHI_TM[0]) | (ch > CHI_TM[-1])].sum()/wt.sum())
    ch = np.concatenate(CHI_CAT[mo]); return float(np.mean([len(D) for D in CAT[mo]])/5), np.percentile(ch, [5, 25, 50, 75, 95]).tolist(), float(np.mean((ch < CHI_TM[0]) | (ch > CHI_TM[-1])))
CMETA = {mo: cat_meta(mo) for mo in ALLM}
CO = A.catalogues_only

# ------------------------------------------------ compute everything
out = dict(meta=dict(T_obs_yr=TOBS, eta_ref='per template', bbh_model=dict(name='LVK Default BBH (Broken Power Law + 2 Peaks, power-law mass ratio, Gaussian spin magnitudes, Gaussian + isotropic tilts, power-law redshift)', hyperposterior=os.path.basename(os.path.dirname(os.path.abspath(A.bbh_hyper))) + '/' + os.path.basename(A.bbh_hyper),
                                    source_file=str(_hf['source_file']), source_md5=str(_hf['source_md5']), n_events=int(_hf['n_events']), n_samples=_ns, n_used=NH, medians=HMED,
                                    kappa=[float(x) for x in np.percentile(HP['lamb'], [5, 50, 95])], z_freeze=ZFREEZE, rate_z0p2_m1_above=RHEAVY, m1_grid=[float(m1g[0]), float(m1g[-1]), len(m1g)], N_per_yr_z_le_1=Ntot_bbh_yr_z1),
                     R_0p2=R02, z_evolution='(1+z)^kappa, marginalised over the hyperposterior', spin_model=SPIN, nspin=A.nspin,
                     templates={t.name: dict(chi_f=t.chikey, chi_settled=t.chif, mass_ratio=t.ratio, eta=t.eta, Mf_det=t.Mf, z=t.z) for t in TPL}, templates_mbh={t.name: dict(chi_f=t.chikey, eta=t.eta, source=t.src) for t in TPLM}, fixed_spin=A.fixed_spin, heavy_spin=HEAVY,
                     ref_ground=os.path.basename(os.path.normpath(A.ref_ground)), ref_space=os.path.basename(os.path.normpath(A.ref_space)), ref_mbh=os.path.basename(os.path.normpath(A.ref_mbh)), catalogues_only=CO,
                     weighted_catalogues={mo: dict(source_file=w['source_file'], source_md5=w['source_md5'], n_entries=int(len(w['z'])), remnant_mass='catalogue m_fin', remnant_spin='HBR2016 precessing fit',
                                                              chi_gt_one=dict(n=int((w['chi'] > 1).sum()), rate_per_yr=float(w['rate'][w['chi'] > 1].sum()), max=float(w['chi'].max()), total_rate_per_yr=float(w['rate'].sum())))   # fitted spins above one are clamped to the edge template like all spins above the grid
                                          for mo, w in WCAT.items()},
                     GW190521_like=dict(m1=85.0, m2=66.0, R=R_190521, chi_f=CHI_190521), GW231123_like=GW231123_LIKE, threshold=8.0, thresholds=sorted(set([8.0] + list(A.thresholds))), eps_E=1.0, normalisation='gross absorbed energy',
                     N_BBH_per_yr_all=Ntot_bbh_yr, catalogue_rates_per_yr={mo: CMETA[mo][0] for mo in ALLM},
                     chi_f_quantiles={**{mo: CMETA[mo][1] for mo in ALLM},
                                      'stellar_q1': np.percentile(CHI_Q[-1], [5, 50, 95]).tolist(), 'stellar_all': np.percentile(CHI_Q, [5, 50, 95]).tolist()},
                     clamped_fraction={mo: CMETA[mo][2] for mo in ALLM},
                     orientation='ET-D, CE: random sky/pol/inclination, single L-shaped IFO; LIGO: the same for the Hanford-Livingston network (quadrature sum, actual detector geometry); space: inclination only (sky/pol-averaged PSD)',
                     reformed=A.reformed, gain_stat=A.gain_stat, amp_scale=A.amp_scale), rates={})
dNdz_store = {}
def rates_for(det, thr):
    """expected numbers with SNR > thr for one detector: stellar BBH, GW190521-like and GW231123-like heavy binaries, the three massive-BH catalogues"""
    e = {}; dNdz = None
    if CO:                                      # --catalogues-only: massive-BH catalogues alone
        for mo in ALLM:
            per, q = cat_eval(det, mo, thr); e[f'{mo}_per_yr'] = dict(mean=float(per.mean()), min=float(per.min()), max=float(per.max())); e[f'{mo}_detected_quantiles'] = q
        e['T_obs_yr'] = TOBS[det]; e['threshold'] = thr
        e['N_mission'] = {**{mo: e[f'{mo}_per_yr']['mean']*TOBS[det] for mo in ALLM}, **{mo + '_min': e[f'{mo}_per_yr']['min']*TOBS[det] for mo in ALLM}, **{mo + '_max': e[f'{mo}_per_yr']['max']*TOBS[det] for mo in ALLM}}
        if det in FCUT: e['f_cut_Hz'] = FCUT[det]; e['N_mission_fcut'] = {mo: float(cat_eval(det, mo, thr, fmin=FCUT[det])[0].mean())*TOBS[det] for mo in ALLM}
        return e, dNdz
    Nh, dNdz, org = bbh_rate(det, thr)          # key BBH_PLPP is kept for the stellar-mass BBH population (now the LVK Default BBH model)
    e['BBH_PLPP_per_yr'] = {'median': float(Nh.mean()), 'lo': float(np.percentile(Nh, 5)), 'hi': float(np.percentile(Nh, 95)), 'posterior_median': float(np.median(Nh))}   # 'median' = posterior-predictive expectation (name kept for the readers of this file)
    e['BBH_detected'] = org
    r190 = fixed_rate(det, 85.0, 66.0, CHI_190521, thr=thr); e['GW190521like_per_yr'] = {'median': R_190521[0]*r190, 'lo': R_190521[1]*r190, 'hi': R_190521[2]*r190}
    g = GW231123_LIKE; r231 = fixed_rate(det, g['m1'], g['m2'], g['chi_f'], thr=thr); e['GW231123like_per_yr'] = {'median': g['R'][0]*r231, 'lo': g['R'][1]*r231, 'hi': g['R'][2]*r231, 'per_unit_rate': r231}
    for mo in ALLM:
        per, q = cat_eval(det, mo, thr); e[f'{mo}_per_yr'] = dict(mean=float(per.mean()), min=float(per.min()), max=float(per.max())); e[f'{mo}_detected_quantiles'] = q
    e['R_for_one_detection_Gpc3yr'] = {f'{int(M)}': (lambda v: (1.0/(TOBS[det]*v)) if v > 0 else float('inf'))(fixed_rate(det, M/2/(1 - 0.048), M/2/(1 - 0.048), CHI_Q[-1], thr=thr))
                                       for M in (100, 200, 300, 500, 1000, 2000, 5000)}
    e['T_obs_yr'] = TOBS[det]; e['threshold'] = thr
    e['N_mission'] = {'BBH_PLPP': e['BBH_PLPP_per_yr']['median']*TOBS[det], 'BBH_PLPP_lo': e['BBH_PLPP_per_yr']['lo']*TOBS[det], 'BBH_PLPP_hi': e['BBH_PLPP_per_yr']['hi']*TOBS[det], 'BBH_PLPP_posterior_median': e['BBH_PLPP_per_yr']['posterior_median']*TOBS[det],
                      'GW190521like': e['GW190521like_per_yr']['median']*TOBS[det], 'GW190521like_hi': e['GW190521like_per_yr']['hi']*TOBS[det], 'GW190521like_lo': e['GW190521like_per_yr']['lo']*TOBS[det],
                      'GW231123like': e['GW231123like_per_yr']['median']*TOBS[det], 'GW231123like_hi': e['GW231123like_per_yr']['hi']*TOBS[det], 'GW231123like_lo': e['GW231123like_per_yr']['lo']*TOBS[det],
                      **{mo: e[f'{mo}_per_yr']['mean']*TOBS[det] for mo in ALLM}, **{mo + '_min': e[f'{mo}_per_yr']['min']*TOBS[det] for mo in ALLM},
                      **{mo + '_max': e[f'{mo}_per_yr']['max']*TOBS[det] for mo in ALLM}}
    if det in FCUT: e['f_cut_Hz'] = FCUT[det]; e['N_mission_fcut'] = {mo: float(cat_eval(det, mo, thr, fmin=FCUT[det])[0].mean())*TOBS[det] for mo in ALLM}
    return e, dNdz
out['rates_by_threshold'] = {f'{t:g}': {} for t in A.thresholds if t != 8.0}
for det in DETS:
    key = f'{det}|Boltzmann'
    e, dNdz_store[key] = rates_for(det, 8.0); out['rates'][key] = e; nmi = e['N_mission']
    print(f"{det:12s} T={TOBS[det]:4.1f} yr | " + ('' if CO else f"BBH {nmi['BBH_PLPP']:.2e} | 190521 {nmi['GW190521like']:.2e} | 231123 {nmi['GW231123like']:.2e} | ") + ' | '.join(f"{mo} {nmi[mo]:.3g}" for mo in ALLM) +
          ('' if CO else f" | R1(300,1000) {e['R_for_one_detection_Gpc3yr']['300']:.3g}, {e['R_for_one_detection_Gpc3yr']['1000']:.3g}"))
    for t_ in out['rates_by_threshold']:
        e5 = rates_for(det, float(t_))[0]; out['rates_by_threshold'][t_][key] = e5; n5 = e5['N_mission']
        print(f"{det:12s} SNR > {t_}: " + ('' if CO else f"BBH {n5['BBH_PLPP']:.2e} | 190521 {n5['GW190521like']:.2e} | 231123 {n5['GW231123like']:.2e} | ") + ' | '.join(f"{mo} {n5[mo]:.3g}" for mo in ALLM))
# ------------------------------------------------ surface phase common to all sources, and the loudest expected signal
# The re-formed gain G(M, chi_f, phi0) multiplies the single-reflection SNR of every source.  One pass per detector builds, for every source class, the
# rate-weighted histogram of ln(single-reflection face-on SNR) in bins of the gain node (remnant spin: NW nodes per template interval; mass: NSUB nodes
# per interval of the gain mass grid).  With Psi_node(y) = rate of sources of the node whose orientation-weighted SNR exceeds e^y, the number above any
# threshold for any gain is N(> thr) = sum_nodes Psi_node(ln thr - ln G_node).  This gives
#   (i)  the counts for each surface phase phi0 of the gain table, the SAME phase for every source: out['phase'] (minimum, median, maximum, mean over phi0);
#   (ii) the loudest expected signal rho_1 [N(> rho_1) = 1 over the mission] for each phase and for the statistic gain (--loudest, key loudest);
#   (iii) a check of the exact threshold counts above, which use the statistic (--gain-stat) of the gain over phi0 separately at every mass and spin.
# Sources with single-reflection face-on SNR below RHO_FLOOR are left out (they cannot reach the thresholds used here).
RHO_FLOOR = 0.02; DLR = 0.02; LR0 = np.log(RHO_FLOOR); NRB = int(np.ceil((np.log(1e6) - LR0)/DLR)); LRC = LR0 + (np.arange(NRB) + 0.5)*DLR
LY0 = np.log(1e-3); NY = int(np.ceil((np.log(1e7) - LY0)/DLR)) + 1; YG = LY0 + np.arange(NY)*DLR
NW, NSUB = 16, 4
def trapw(x):
    w = np.zeros_like(x); d = np.diff(x); w[:-1] += d/2; w[1:] += d/2; return w
_SMAT = {}
def smat(kind):
    if kind not in _SMAT: _SMAT[kind] = 1.0 - np.searchsorted(W[kind], np.exp(YG[None, :] - LRC[:, None]))/W[kind].size      # (NRB, NY): P(w rho_bin > e^y)
    return _SMAT[kind]
class GainNodes:
    """ln G on the nodes (spin node, mass node): for every surface phase of the gain table (LG) and for the statistic over phi0 used elsewhere in this script (LGS).
    The interpolation is that of the rest of the script: G linear in ln M (Template.G), ln G linear in chi_f between neighbouring templates (rho_opt)."""
    def __init__(self, tl, cht):
        self.tl, self.cht = list(tl), np.asarray(cht, float); nT = len(self.tl); self.on = self.tl[0].gain is not None; self.ncn = (nT - 1)*NW + 1; self.nmn = 1; self.K = 0; self.phi0 = np.zeros(0)
        if not self.on: return
        GM = self.tl[0].GM; assert all(np.allclose(t.GM, GM) and t.Gtab.shape == self.tl[0].Gtab.shape and t.ratio == 1.0 for t in self.tl), 'templates must share the gain grids'
        self.GM = GM; self.lm0 = np.log(GM[0]); self.dlm = np.log(GM[1]/GM[0])/NSUB; self.nmn = (len(GM) - 1)*NSUB + 1; self.phi0 = self.tl[0].phi0; self.K = len(self.phi0)
        fr = np.arange(self.nmn)/NSUB; j0 = np.minimum(fr.astype(int), len(GM) - 2); wm = (fr - j0)[:, None]
        def tab(a): return (1 - wm)*a[j0] + wm*a[j0 + 1]
        LT = np.stack([np.log(tab(t.Gtab)) for t in self.tl]); LS = np.stack([np.log(tab(t.gain[:, None]))[:, 0] for t in self.tl])      # (nT, nmn, K), (nT, nmn)
        if nT == 1: self.LG, self.LGS = LT, LS
        else:
            b = np.arange(self.ncn); i = np.minimum(b//NW, nT - 2); wc = (b - i*NW)/NW
            self.LG = (1 - wc)[:, None, None]*LT[i] + wc[:, None, None]*LT[i + 1]; self.LGS = (1 - wc)[:, None]*LS[i] + wc[:, None]*LS[i + 1]
    def mnode(self, Mf_):
        """mass node of the gain table"""
        Mf_ = np.asarray(Mf_, float); return np.rint((np.log(np.clip(Mf_, self.GM[0], self.GM[-1])) - self.lm0)/self.dlm).astype(np.int64) if self.on else np.zeros(Mf_.shape, np.int64)
    def node(self, Mf_, chi_):
        """node id of every source: 2*(spin node*nmn + mass node) + (1 if the spin lies outside the template range)"""
        Mf_ = np.asarray(Mf_, float); chi_ = np.broadcast_to(np.asarray(chi_, float), Mf_.shape); nT = len(self.tl)
        im = np.rint((np.log(np.clip(Mf_, self.GM[0], self.GM[-1])) - self.lm0)/self.dlm).astype(np.int64) if self.on else np.zeros(Mf_.shape, np.int64)
        if nT == 1: return 2*im
        c = np.clip(chi_, self.cht[0], self.cht[-1]); i = np.clip(np.searchsorted(self.cht, c) - 1, 0, nT - 2)
        ic = i*NW + np.rint((c - self.cht[i])/(self.cht[i + 1] - self.cht[i])*NW).astype(np.int64)
        return 2*(ic*self.nmn + im) + ((chi_ < self.cht[0]) | (chi_ > self.cht[-1]))
    def exact(self, Mf_, chi_, phases=True):
        """ln G of individual sources without the node rounding: (n, K) for the phases (None if phases is False) and (n,) for the statistic gain"""
        Mf_ = np.asarray(Mf_, float); chi_ = np.broadcast_to(np.asarray(chi_, float), Mf_.shape); n = Mf_.size; nT = len(self.tl)
        if not self.on: return (np.zeros((n, 0)) if phases else None), np.zeros(n)
        x = (np.log(np.clip(Mf_, self.GM[0], self.GM[-1])) - self.lm0)/(self.dlm*NSUB); j0 = np.minimum(x.astype(int), len(self.GM) - 2); wm = (x - j0)[:, None]
        def tb(t, m): return (np.log((1 - wm[m])*t.Gtab[j0[m]] + wm[m]*t.Gtab[j0[m] + 1]) if phases else 0.0), np.log((1 - wm[m, 0])*t.gain[j0[m]] + wm[m, 0]*t.gain[j0[m] + 1])
        if nT == 1: return tb(self.tl[0], np.ones(n, bool))
        c = np.clip(chi_, self.cht[0], self.cht[-1]); i = np.clip(np.searchsorted(self.cht, c) - 1, 0, nT - 2); w = (c - self.cht[i])/(self.cht[i + 1] - self.cht[i]); LK = np.zeros((n, self.K)) if phases else None; LS = np.zeros(n)
        for ti in range(nT - 1):
            m = i == ti
            if not m.any(): continue
            (a0, s0), (a1, s1) = tb(self.tl[ti], m), tb(self.tl[ti + 1], m); LS[m] = (1 - w[m])*s0 + w[m]*s1
            if phases: LK[m] = (1 - w[m, None])*a0 + w[m, None]*a1
        return LK, LS
    def lg(self, u):
        if not self.on: return np.zeros((len(u), 0)), np.zeros(len(u))
        ic, im = (u//2)//self.nmn, (u//2) % self.nmn; return self.LG[ic, im], self.LGS[ic, im]
GN_S = GainNodes([REF['ground']] if A.fixed_spin else TPL, CHI_T); GN_M = GainNodes([REF['mbh']] if A.fixed_spin else TPLM, CHI_TM)
KPH = GN_M.K; PHI0 = GN_M.phi0; assert GN_S.K == KPH
def _rows(nid, lr, wt):
    ok = (lr >= LR0) & (lr < LR0 + NRB*DLR) & (wt > 0); u, inv = np.unique(nid[ok], return_inverse=True)
    return u, np.bincount(inv*NRB + ((lr[ok] - LR0)/DLR).astype(np.int64), weights=wt[ok], minlength=len(u)*NRB).reshape(len(u), NRB)
def _lr(r): return np.log(np.maximum(r, 1e-300))
def class_hists(det):
    """source classes of one detector: name -> (gain nodes, node ids, histogram [per year], evaluated on the full threshold grid?)"""
    Hc = {}; wz = trapw(zg)
    if not CO:
        nid0 = GN_S.node(np.broadcast_to(MF_BBH[..., None], CHI_BBH.shape), CHI_BBH).ravel(); im0 = GN_S.mnode(MF_BBH); acc_k, acc_w = [], []   # gain node of every source: mass node of the mass in the surface logarithm, (1+z) M_f
        for k, z in enumerate(zg):
            rmax = max(np.exp(logrho_T(t, det, MF_BBH.ravel(), np.full(MF_BBH.size, z), ETA_BBH.ravel(), False)).max() for t in TPL + [REF['ground']])
            if rmax < RHO_FLOOR: continue
            lr = _lr(rho_spin(det, MF_BBH, z, ETA_BBH, CHI_BBH, gain=False)).ravel(); ok = (lr >= LR0) & (lr < LR0 + NRB*DLR)
            if not ok.any(): continue
            wt = np.broadcast_to(cellrate(z).reshape(M1.shape)[..., None]/A.nspin, CHI_BBH.shape).ravel()*(dVdz[k]/(1 + z)*wz[k])
            nid = nid0 + 2*np.broadcast_to((GN_S.mnode(ec.wall_mass_from_source(MF_BBH, z)) - im0)[..., None], CHI_BBH.shape).ravel()
            uk, ik = np.unique(nid[ok]*NRB + ((lr[ok] - LR0)/DLR).astype(np.int64), return_inverse=True); acc_k.append(uk); acc_w.append(np.bincount(ik, weights=wt[ok], minlength=len(uk)))
        if acc_k:
            uk, ik = np.unique(np.concatenate(acc_k), return_inverse=True); wk = np.bincount(ik, weights=np.concatenate(acc_w), minlength=len(uk)); u, iu = np.unique(uk//NRB, return_inverse=True)
            H = np.zeros((len(u), NRB)); H[iu, uk % NRB] = wk
        else: u = np.zeros(0, np.int64); H = np.zeros((0, NRB))
        Hc['BBH_PLPP'] = (GN_S, u, H, True)
        for nm, m1_, m2_, chi_, R_ in (('GW190521like', 85.0, 66.0, CHI_190521, R_190521[0]), ('GW231123like', GW231123_LIKE['m1'], GW231123_LIKE['m2'], GW231123_LIKE['chi_f'], GW231123_LIKE['R'][0])):
            Mf_, eta = remnant(np.array(m1_), np.array(m2_)); Mv = np.full(zg.size, float(Mf_)); cv = np.full(zg.size, chi_)
            Hc[nm] = (GN_S,) + _rows(GN_S.node(ec.wall_mass_from_source(Mv, zg), cv), _lr(rho_opt(det, Mv, zg, np.full(zg.size, float(eta)), cv, gain=False)), R_*dVdz/(1 + zg)*wz) + (True,)
    for mo in ALLM:
        ch_ = list(cat_chunks(mo)); nreal = len(ch_); parts = []
        for ir, (Mf_, z_, eta, ch, wt) in enumerate(ch_):
            lr = _lr(rho_opt(det, Mf_, z_, eta, ch, mbh=True, gain=False)); Mw_ = ec.wall_mass_from_source(Mf_, z_); nid = GN_M.node(Mw_, ch); parts.append((nid, lr, wt, f_line(Mf_, z_, ch)))   # Mw_: mass in the surface logarithm (gain table)
            clampv = (ch < CHI_TM[0]) | (ch > CHI_TM[-1]); Hc[f'{mo}#{ir}'] = ('exact', GN_M, Mw_, ch, lr, wt, clampv)            # every realisation (or the weighted catalogue): thresholds of the tables, source by source without binning
            if det in FCUT: Hc[f'{mo}|fcut#{ir}'] = ('exact', GN_M, Mw_, ch, lr, wt*(f_line(Mf_, z_, ch) >= FCUT[det]), clampv)
        nid, lr, wt, fl = (np.concatenate(x) for x in zip(*parts))
        Hc[mo] = (GN_M,) + _rows(nid, lr, wt/nreal) + (True,)                                              # mean over the realisations
        if det in FCUT: Hc[f'{mo}|fcut'] = (GN_M,) + _rows(nid, lr, wt/nreal*(fl >= FCUT[det])) + (False,)
    return Hc
THRX = np.array(sorted(set([8.0] + [float(t_) for t_ in A.thresholds])))                                   # thresholds of the tables
THRG = np.unique(np.r_[np.geomspace(2*RHO_FLOOR, 1e5, 640), THRX]); THRP = np.unique(np.r_[np.geomspace(2*RHO_FLOOR, 1e5, 96), THRX])   # threshold grids: statistic gain / each phase
def n_curves(Hc, det):
    """N(> thr) per year of every class: 'stat' at the statistic gain on THRG (thr-only classes: THRX), 'phase' (KPH, n_thr) on THRP (or THRX), and the part from clamped spins"""
    S = smat(ORI[det]); res = {}
    for nm, v_ in Hc.items():
        if v_[0] == 'exact':
            _, GN, Mf_, ch, lr, wt, clampv = v_; LS = GN.exact(Mf_, ch, phases=False)[1]; nk = np.zeros((GN.K, len(THRX))); ck = np.zeros_like(nk); ns = np.zeros(len(THRX)); cs = np.zeros(len(THRX))
            for it, t_ in enumerate(THRX): p = pdet(np.exp(lr + LS), ORI[det], t_)*wt; ns[it] = p.sum(); cs[it] = p[clampv].sum()
            act = np.where((wt > 0) & (lr + (GN.LG.max() if GN.K else 0.0) >= np.log(THRX.min())))[0]               # sources that can reach the lowest threshold at some phase (orientation factor <= 1)
            for c0 in range(0, len(act) if GN.K else 0, 20000):
                a_ = act[c0:c0 + 20000]; LK = GN.exact(Mf_[a_], ch[a_])[0]; lra = lr[a_, None] + LK
                for it, t_ in enumerate(THRX): pk = pdet(np.exp(lra), ORI[det], t_)*wt[a_, None]; nk[:, it] += pk.sum(0); ck[:, it] += pk[clampv[a_]].sum(0)
            res[nm] = dict(stat=ns, stat_clamp=cs, phase=nk, phase_clamp=ck, thr_stat=THRX, thr_phase=THRX); continue
        GN, u, H, full = v_
        tg, tp_ = (THRG, THRP) if full else (THRX, THRX); R = len(u)
        if R == 0: res[nm] = dict(stat=np.zeros(len(tg)), stat_clamp=np.zeros(len(tg)), phase=np.zeros((GN.K, len(tp_))), phase_clamp=np.zeros((GN.K, len(tp_))), thr_stat=tg, thr_phase=tp_); continue
        Psi = H @ S; LGk, LGs = GN.lg(u); rows = np.arange(R)[:, None]; clamp = (u % 2 == 1)
        def ev(lg, lthr):
            y = (lthr[None, :] - lg[:, None] - LY0)/DLR; j0 = np.clip(np.floor(y).astype(np.int64), 0, NY - 2); f = np.clip(y - j0, 0.0, 1.0); v = (1 - f)*Psi[rows, j0] + f*Psi[rows, j0 + 1]
            return v.sum(0), v[clamp].sum(0)
        ns, cs = ev(LGs, np.log(tg)); nk = np.zeros((GN.K, len(tp_))); ck = np.zeros_like(nk)
        for j in range(GN.K): nk[j], ck[j] = ev(LGk[:, j], np.log(tp_))
        res[nm] = dict(stat=ns, stat_clamp=cs, phase=nk, phase_clamp=ck, thr_stat=tg, thr_phase=tp_)
    return res
def rho1(Nc, thr):
    if Nc[0] < 1: return None                                       # fewer than one source above the floor 2*RHO_FLOOR
    i = int(np.where(Nc >= 1)[0].max())
    if i == len(thr) - 1 or Nc[i + 1] <= 0: return float(thr[i])
    return float(np.exp(np.log(thr[i]) + (np.log(Nc[i]) - 0.0)/(np.log(Nc[i]) - np.log(Nc[i + 1]))*(np.log(thr[i + 1]) - np.log(thr[i]))))
def _st(v):
    v = np.asarray(v, float); return dict(min=float(v.min()), median=float(np.median(v)), max=float(v.max()), mean=float(v.mean()), phi0_min=float(PHI0[int(v.argmin())]), phi0_max=float(PHI0[int(v.argmax())]))
def _st1(v):                                                         # statistics of rho_1 over the phases (None: fewer than one source above the floor at that phase)
    if any(x is None for x in v): return dict(min=None, median=(None if sum(x is None for x in v) > len(v)/2 else float(np.median([x for x in v if x is not None]))), max=(max([x for x in v if x is not None]) if any(x is not None for x in v) else None))
    return dict(min=float(min(v)), median=float(np.median(v)), max=float(max(v)))
PH = dict(n_phase=int(KPH), phi0=[float(x) for x in PHI0], common_phase=True, rho_floor=RHO_FLOOR, nodes=dict(per_template_interval=NW, per_mass_interval=NSUB, dln_rho=DLR), counts={f'{t_:g}': {} for t_ in THRX}, counts_fcut={f'{t_:g}': {} for t_ in THRX},
          clamped_share={f'{t_:g}': {} for t_ in THRX}, realisation_range={f'{t_:g}': {} for t_ in THRX}, loudest={}, check={})
if A.loudest: out['loudest'] = {}
CLS = ([] if CO else ['BBH_PLPP', 'GW190521like', 'GW231123like']) + ALLM
for det in DETS:
    key = f'{det}|Boltzmann'; T_ = TOBS[det]; Rr = n_curves(class_hists(det), det); zero = np.zeros(len(THRG)); zerop = np.zeros((KPH, len(THRP)))
    def at(Nc, t_, thr=THRG): return float(np.exp(np.interp(np.log(t_), np.log(thr), np.log(np.maximum(Nc, 1e-300)))))
    def ix(t_, full=True): return int(np.argmin(np.abs((THRP if full else THRX) - t_)))
    # (a) statistic gain: loudest expected signal (as before) and the check of the exact counts
    Ncl = {k_: T_*Rr[k_]['stat'] for k_ in CLS}; stellar = zero if CO else Ncl['BBH_PLPP']
    exact = {'8': out['rates'][key]['N_mission'], **{t_: out['rates_by_threshold'][t_][key]['N_mission'] for t_ in out['rates_by_threshold']}}
    chk = {k_: {f'hist{t_}': at(Ncl[k_], float(t_)) for t_ in exact} | {f'exact{t_}': exact[t_][k_] for t_ in exact} for k_ in CLS}
    for mo in ALLM:                                              # Klein catalogues: the source-by-source values of the phase machinery at the statistic gain must equal the exact counts
        ks = [k_ for k_ in Rr if k_.startswith(mo + '#')]
        if ks: chk[mo + '|sources'] = {f'hist{t_}': float(T_*np.mean([Rr[k_]['stat'][ix(float(t_), False)] for k_ in ks])) for t_ in exact} | {f'exact{t_}': exact[t_][mo] for t_ in exact}
    if det in FCUT:
        for mo in ALLM: chk[mo + '|fcut'] = {f'hist{t_}': float(T_*Rr[mo + '|fcut']['stat'][ix(float(t_), False)]) for t_ in exact} | {f'exact{t_}': (out['rates'][key] if t_ == '8' else out['rates_by_threshold'][t_][key])['N_mission_fcut'][mo] for t_ in exact}
    PH['check'][det] = chk
    if A.loudest:
        out['loudest'][det] = L_ = dict(T_obs_yr=T_, floor=2*RHO_FLOOR,
            rho1={**({} if CO else {'stellar': rho1(stellar, THRG), 'GW190521like': rho1(Ncl['GW190521like'], THRG), 'GW231123like': rho1(Ncl['GW231123like'], THRG)}), **{mo: rho1(Ncl[mo] + stellar, THRG) for mo in ALLM}},
            N_above={f'{t_:g}': {**({} if CO else {'stellar': at(stellar, t_)}), **{mo: at(Ncl[mo] + stellar, t_) for mo in ALLM}} for t_ in (0.1, 0.3, 1, 2, 3, 5, 8)},
            check={k_: dict(hist8=chk[k_]['hist8'], exact8=chk[k_]['exact8'], hist5=chk[k_].get('hist5'), exact5=chk[k_].get('exact5')) for k_ in CLS})
        print(f"{det:12s} loudest expected SNR (N = 1): stellar BBH {L_['rho1'].get('stellar')}, " + ', '.join(f"{mo} {L_['rho1'][mo]}" for mo in ALLM) +
              ' | check hist/exact at 8: ' + ', '.join(f"{k_} {v_['hist8']:.3g}/{v_['exact8']:.3g}" for k_, v_ in L_['check'].items() if v_['exact8'] > 0))
    # (b) one surface phase for all sources
    if KPH:
        for t_ in THRX:
            tk = f'{t_:g}'; j = ix(t_); jx = ix(t_, False)
            def _real(mo, key='phase', tag=''):                    # (n_real, KPH) per-realisation values at this threshold, or None for a weighted catalogue
                ks = [k_ for k_ in Rr if k_.startswith(mo + tag + '#')]; return np.stack([Rr[k_][key][:, jx] for k_ in ks]) if ks else None
            def _cnt(k_): r_ = _real(k_) if k_ in ALLM else None; return T_*(Rr[k_]['phase'][:, j] if r_ is None else r_.mean(0))
            PH['counts'][tk][det] = {k_: _st(_cnt(k_)) for k_ in CLS}
            PH['clamped_share'][tk][det] = {mo: (lambda n_, c_: _st(np.where(n_ > 0, c_/np.maximum(n_, 1e-300), 0.0)) | dict(any=bool((n_ > 0).any())))(
                *((Rr[mo]['phase'][:, j], Rr[mo]['phase_clamp'][:, j]) if _real(mo) is None else (_real(mo).mean(0), _real(mo, 'phase_clamp').mean(0)))) for mo in ALLM}
            PH['realisation_range'][tk][det] = {mo: (lambda v_: [float(T_*v_.min()), float(T_*v_.max())])(Rr[mo]['phase'][:, j] if _real(mo) is None else _real(mo)) for mo in ALLM}
            if det in FCUT: PH['counts_fcut'][tk][det] = {mo: _st(T_*(Rr[mo + '|fcut']['phase'][:, jx] if _real(mo, tag='|fcut') is None else _real(mo, tag='|fcut').mean(0))) for mo in ALLM}
        sp = zerop if CO else T_*Rr['BBH_PLPP']['phase']
        PH['loudest'][det] = {**({} if CO else {'stellar': _st1([rho1(sp[j_], THRP) for j_ in range(KPH)]), 'GW190521like': _st1([rho1(T_*Rr['GW190521like']['phase'][j_], THRP) for j_ in range(KPH)]),
                                                 'GW231123like': _st1([rho1(T_*Rr['GW231123like']['phase'][j_], THRP) for j_ in range(KPH)])}),
                              **{mo: _st1([rho1(T_*Rr[mo]['phase'][j_] + sp[j_], THRP) for j_ in range(KPH)]) for mo in ALLM}}
    del Rr
out['phase'] = PH
_dev = [(d_, k_, t_, v_[f'hist{t_}']/v_[f'exact{t_}'] - 1) for d_, c_ in PH['check'].items() for k_, v_ in c_.items() for t_ in ('8', '5') if v_.get(f'exact{t_}') and v_[f'exact{t_}'] > 1e-3]
if _dev: _w = max(_dev, key=lambda x: abs(x[3])); print(f"histogram counts against the exact threshold counts (statistic gain, {len(_dev)} entries above 1e-3): largest deviation {100*_w[3]:+.2f}% ({_w[0]}, {_w[1]}, SNR > {_w[2]})")
if KPH:
    # the counts of this file become those at the median over the common phase; the exact counts with the statistic of the gain taken separately at every mass and spin are kept as N_mission_pointwise
    def apply_phase(o, st):
        for tk, blk in [('8', o['rates'])] + [(t_, o['rates_by_threshold'][t_]) for t_ in o['rates_by_threshold']]:
            for det in DETS:
                e = blk[f'{det}|Boltzmann']; nm = e['N_mission']; e.setdefault('N_mission_pointwise', dict(nm)); c = PH['counts'][tk][det]
                for k_ in CLS:
                    old = e['N_mission_pointwise'][k_]; new = c[k_][st]; f_ = (new/old) if old > 0 else 1.0; nm[k_] = new
                    for sfx in ('_lo', '_hi', '_posterior_median'):
                        if k_ + sfx in nm: nm[k_ + sfx] = e['N_mission_pointwise'][k_ + sfx]*f_
                    pk = k_ + '_per_yr'
                    if pk in e and 'mean' not in e[pk]: e.setdefault(pk + '_pointwise', dict(e[pk])); e[pk] = {a_: (b_*f_ if a_ != 'per_unit_rate' else b_*f_) for a_, b_ in e[pk + '_pointwise'].items()}
                for mo in ALLM:
                    lo_, hi_ = PH['realisation_range'][tk][det][mo]; nm[mo + '_min'] = lo_; nm[mo + '_max'] = hi_; e[f'{mo}_per_yr'] = dict(mean=nm[mo]/TOBS[det], min=lo_/TOBS[det], max=hi_/TOBS[det])
                    q = e.get(f'{mo}_detected_quantiles'); cs = PH['clamped_share'][tk][det][mo]
                    if q is not None: q.setdefault('clamped_share_pointwise', q['clamped_share']); q['clamped_share'] = cs[st]
                    elif cs['any'] and st == 'max': e[f'{mo}_detected_quantiles'] = dict(clamped_share=cs[st], note='signals only at some surface phases')
                if det in FCUT: e.setdefault('N_mission_fcut_pointwise', dict(e['N_mission_fcut'])); e['N_mission_fcut'] = {mo: PH['counts_fcut'][tk][det][mo][st] for mo in ALLM}
        if 'loudest' in o:
            for det in DETS:
                r1 = o['loudest'][det]['rho1']; o['loudest'][det].setdefault('rho1_pointwise', dict(r1))
                for k_ in r1: r1[k_] = PH['loudest'][det][k_][st]
        o['meta']['counts'] = f'{st} over a surface phase common to all sources ({KPH} phases); N_mission_pointwise: statistic {A.gain_stat} of the gain at every mass and spin separately'
        return o
    apply_phase(out, 'median')
def z8_reach(det, t):
    Ms, zz, G0 = grids[(det, t.name)]; Gs = A.amp_scale*G0*t.G(ec.wall_mass_from_source(Ms[None, :], zz[:, None])); best = (float('nan'), float('nan'))
    for j in range(Gs.shape[1]):
        c_ = Gs[:, j]; ok = np.where(c_ >= 8)[0]
        if not len(ok): continue
        i_ = ok.max(); zr = zz[-1] if i_ == len(zz) - 1 else float(np.exp(np.log(zz[i_]) + (np.log(c_[i_]) - np.log(8))/(np.log(c_[i_]) - np.log(max(c_[i_+1], 1e-30)))*(np.log(zz[i_+1]) - np.log(zz[i_]))))
        if not np.isfinite(best[0]) or zr > best[0]: best = (zr, float(Ms[j]))
    return dict(z8=best[0], M_at_z8=best[1])
def reach_block(): return {f'{d_}|{t.name}': z8_reach(d_, t) for d_ in DETS for t in ALLT}
out['reach'] = reach_block()
def write_phase_sets(blocks=()):
    """--phase-sets MIN_DIR MAX_DIR: the same file at the least and at the most favourable surface phase common to all sources.  Counts, clamped shares and loudest
    expected signals are the minimum / maximum over the common phase; single-source items (reach and the blocks passed in: reference events, spin scan) take the
    minimum / maximum of the gain over the phase at each mass.  Everything else is copied from the main (median) file."""
    if not (A.phase_sets and KPH): return
    import copy
    for st, d_ in zip(('min', 'max'), A.phase_sets):
        os.makedirs(d_, exist_ok=True); o = apply_phase(copy.deepcopy(out), st); keep = {t.name: t.gain for t in ALLT}
        for t in ALLT: t.gain = t.gstat[st]
        try:
            o['reach'] = reach_block()
            for k_, fn in blocks: o[k_] = fn()
        finally:
            for t in ALLT: t.gain = keep[t.name]
        o['meta']['gain_stat'] = st; o['meta']['single_source'] = f'reach, reference events and spin scan: {st} of the gain over the surface phase at each mass'
        json.dump(o, open(f'{d_}/population_rates.json', 'w'), indent=1); print('->', f'{d_}/population_rates.json ({st} over the common surface phase)')
json.dump(out, open(f'{FIG}/population_rates.json', 'w'), indent=1)
if CO:
    write_phase_sets(); print('->', f'{FIG}/population_rates.json (catalogues only)'); sys.exit(0)

# ------------------------------------------------ display samples
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False})
LEV = [1, 3, 8, 30, 100, 300, 1000, 3000, 1e4]
NAMES = {'ET-D': 'Einstein Telescope (ET-D)', 'CE': 'Cosmic Explorer', 'LISA': 'LISA', 'Taiji': 'Taiji', 'TianQin': 'TianQin', 'DECIGO': 'DECIGO', 'aLIGO design': 'LIGO Hanford-Livingston, design', 'A+': 'LIGO Hanford-Livingston, A+'}
VIEW_M = {'aLIGO design': (10.0, 1e4), 'A+': (10.0, 1e4), 'ET-D': (10.0, 1e4), 'CE': (10.0, 1e4), 'LISA': (1e2, 1e9), 'Taiji': (1e2, 1e9), 'TianQin': (1e2, 1e9), 'DECIGO': (1e2, 1e9)}
VIEW_Z = {'aLIGO design': (3e-4, 0.5), 'A+': (3e-4, 0.5), 'ET-D': (1e-3, 3.0), 'CE': (1e-3, 3.0), 'LISA': (5e-2, 20.0), 'Taiji': (5e-2, 20.0), 'TianQin': (5e-2, 20.0), 'DECIGO': (5e-2, 20.0)}
MK = {'pop3': ('o', '#ff4040', 'pop3'), 'Q3_nodelays': ('s', '#3fa9ff', 'Q3-nodelays'), 'Q3_delays': ('^', '#7dff4a', 'Q3-delays')}
for _k, _mo in enumerate(WCAT): MK[_mo] = (('D', 'v', 'P', 'X')[_k % 4], ('#d17bff', '#ffd23f', '#ff9f40', '#40e0d0')[_k % 4], _mo.replace('_', '-'))
NSHOW = 600                                  # weighted catalogues: at most this many events of the mission realisation are drawn
CHI_MED = np.ascontiguousarray(np.broadcast_to(np.median(CHI_Q, 1)[None, :, None], M1.shape + (1,)))
nS = 2500; cz = np.cumsum(np.r_[0, 0.5*(Rz_shape[1:]*dVdz[1:]/(1 + zg[1:]) + Rz_shape[:-1]*dVdz[:-1]/(1 + zg[:-1]))*np.diff(zg)]); cz /= cz[-1]
zs = np.interp(rng.uniform(size=nS), cz, zg); cm = np.cumsum(pm.ravel()); cm /= cm[-1]; ii = np.searchsorted(cm, rng.uniform(size=nS)); Mfs = MF_BBH.ravel()[ii]
ZLOW = 0.3; NLOW = 10.0*float(np.interp(ZLOW, zg, cz))*Ntot_bbh_yr
nL = rng.poisson(NLOW); zL = np.interp(rng.uniform(0, np.interp(ZLOW, zg, cz), size=nL), cz, zg); iL = np.searchsorted(cm, rng.uniform(size=nL)); MfL = MF_BBH.ravel()[iL]
hi_ = zs >= ZLOW; zs, Mfs = zs[hi_], Mfs[hi_]
dz = np.gradient(zg)
def ground_inside(det, T=10.0):
    """Poisson draw of all stellar BBHs in T yr with face-on SNR > 1 (median rate; display uses the median chi_f of each mass ratio)"""
    cells = []; N1 = 0.0; N8 = 0.0
    for k, z in enumerate(zg):
        r = pdet_spin_avg(det, MF_BBH, z, ETA_BBH, CHI_MED)[1][..., 0].ravel(); ok = np.where(r > 1)[0]
        if not len(ok): continue
        w = cellrate(z)[ok]*dVdz[k]/(1 + z)*dz[k]*T; N1 += w.sum(); N8 += w[r[ok] > 8].sum(); cells.append((np.full(len(ok), k), ok, w, r[ok]))
    if not cells: return dict(M=np.array([]), z=np.array([]), rho=np.array([]), N1=0.0, N8=0.0)
    kk, oo, ww, rr = (np.concatenate(c_) for c_ in zip(*cells)); n = rng.poisson(N1); pick = rng.choice(len(ww), size=n, p=ww/ww.sum())
    hz = np.log(zg[1]/zg[0]); hm = np.log(m1g[1]/m1g[0])
    zz_ = zg[kk[pick]]*np.exp(rng.uniform(-hz/2, hz/2, n)); MM_ = MF_BBH.ravel()[oo[pick]]*np.exp(rng.uniform(-hm/2, hm/2, n))
    return dict(M=MM_, z=zz_, rho=rr[pick], N1=float(N1), N8=float(N8), zmax=float(zg[kk].max()))
GIN = {det: ground_inside(det) for det in ('ET-D', 'CE', 'aLIGO design', 'A+')}
TC = {mo: rng.uniform(0, 5.0, len(CAT[mo][0])) for mo in MODELS}; SIN = {}
RNG_TJ = np.random.default_rng(A.seed + 7)      # Taiji (added later) draws from its own stream, so that the realisations shown for the other detectors do not change
for det in ('LISA', 'TianQin', 'DECIGO', 'Taiji'):
    for mo in MODELS:
        D = CAT[mo][0]; keep = TC[mo] < TOBS[det]; Mf_, eta = remnant(D[keep, 1], D[keep, 2]); r = rho_opt(det, Mf_, D[keep, 0], eta, CHI_CAT[mo][0][keep], mbh=True)
        SIN[(det, mo)] = dict(M=Mf_, z=D[keep, 0], rho=r, pd=pdet(r, 'space'), chi=CHI_CAT[mo][0][keep])
    for mo, w in WCAT.items():              # one Poisson realisation of the mission from the weighted catalogue
        n_ = (RNG_TJ if det == 'Taiji' else rng).poisson(w['rate']*TOBS[det]); idx = np.repeat(np.arange(n_.size), n_); r = rho_opt(det, w['Mf'][idx], w['z'][idx], w['eta'][idx], w['chi'][idx], mbh=True)
        SIN[(det, mo)] = dict(M=w['Mf'][idx], z=w['z'][idx], rho=r, pd=pdet(r, 'space'), chi=w['chi'][idx])
# the two reference events at their own spins (GW231123-like: source-frame 223.8 Msun at z = 0.39)
EV = {'GW150914': dict(M=remnant(36.0, 29.0)[0], z=0.09, eta=remnant(36.0, 29.0)[1], chi=0.7268), 'GW231123': dict(M=223.8, z=0.39, eta=137*103/240**2, chi=0.84)}
def events_block(): return {f'{ev}|{det}': float(rho_opt(det, v['M'], v['z'], v['eta'], v['chi'])[0]) for ev, v in EV.items() for det in DETS}
out['events'] = events_block()
# the GW231123-like binary (same masses, same distance) with other remnant spins: the spin dependence of the SNR of one source.  chi_default_model: 5, 50 and 95 per cent
# remnant spins that the Default spin model gives a binary of this mass ratio
_g = EV['GW231123']; _cdm = np.percentile(CHI_Q[int(np.argmin(np.abs(qg - 103.0/137.0)))], [5, 50, 95]).tolist(); _scan = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.84]
def spin_scan_block():
    return dict(source='GW231123-like: M_f = 223.8 Msun (source frame), z = 0.39', chi=_scan, chi_default_model=_cdm,
                rho={det: [float(rho_opt(det, _g['M'], _g['z'], _g['eta'], c)[0]) for c in _scan] for det in DETS},
                rho_default_model={det: [float(rho_opt(det, _g['M'], _g['z'], _g['eta'], c)[0]) for c in _cdm] for det in DETS})
out['spin_scan'] = spin_scan_block()
out['display'] = {**{det: dict(T_yr=10.0, z_max_rho_fo_gt1=GIN[det].get('zmax', 0.0), expected_rho_fo_gt1=GIN[det]['N1'], expected_rho_fo_gt8=GIN[det]['N8'], drawn_rho_fo_gt1=int(len(GIN[det]['rho'])),
                          drawn_rho_fo_gt8=int((GIN[det]['rho'] > 8).sum())) for det in GIN},
                  **{f'{det}|{mo}': dict(T_yr=TOBS[det], n_events=int(len(v['rho'])), n_rho_fo_gt1=int((v['rho'] > 1).sum()), n_rho_fo_gt8=int((v['rho'] > 8).sum()),
                                         n_pdet_gt05=int((v['pd'] > 0.5).sum())) for (det, mo), v in SIN.items()}}
json.dump(out, open(f'{FIG}/population_rates.json', 'w'), indent=1)
write_phase_sets((('events', events_block), ('spin_scan', spin_scan_block)))
for k, v in out['display'].items(): print('display', k, v)
def fmt_n(x):
    if x <= 0 or not np.isfinite(x): return '0'
    if x < 0.01: return f'{x:.0e}'.replace('e-0', 'e-')
    if x >= 100: return f'{float(f"{x:.2g}"):.0f}'
    return f'{x:.2g}'
TBY = {t.name: t for t in ALLT}
def plane(det, t):
    Ms, zz, G0 = grids[(det, t.name)]; return Ms, zz, A.amp_scale*G0*t.G(ec.wall_mass_from_source(Ms[None, :], zz[:, None]))
def panel(ax, det, let, ylab=True, rlab=True, compact=False):     # compact: info box with fewer, longer lines (wide panels of Fig. 8)
    ref = REF[KIND[det]]; Ms, zz, G = plane(det, ref)
    cf = ax.contourf(Ms, zz, np.where(G > 0.3, G, np.nan), levels=LEV + [3e4], norm=LogNorm(1, 3e4), cmap='viridis', zorder=0)
    if (G >= 30).any():
        cl = ax.contour(Ms, zz, G, levels=[l for l in (30, 100, 1000) if G.max() > l], colors='w', linewidths=0.5, alpha=0.7); ax.clabel(cl, fmt='%g', fontsize=6)
    ax.contour(Ms, zz, G, levels=[8], colors='w', linewidths=1.8)
    if A.reformed: ax.contour(Ms, zz, grids[(det, ref.name)][2], levels=[8], colors='0.55', linewidths=0.9)
    for tn, ls_ in ((('GW231123', '--'),) if det in GRD else (('T_chi0p78', '--'), ('T_chi0p95', ':'))):
        if tn in TBY: Mx, zx, Gx = plane(det, TBY[tn]); ax.contour(Mx, zx, Gx, levels=[8], colors='#ffb000', linewidths=1.1, linestyles=ls_)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(*VIEW_M[det]); ax.set_ylim(*VIEW_Z[det]); ax.set_facecolor('0.88')
    e = out['rates'][f'{det}|Boltzmann']['N_mission']
    if det in GRD:
        ax.scatter(Mfs, zs, s=1.2, c='k', alpha=0.35, lw=0, zorder=2); ax.scatter(MfL, zL, s=2.0, c='k', alpha=0.6, lw=0, zorder=2)
        ax.axhline(ZLOW, color='k', lw=0.4, ls=(0, (2, 3)), alpha=0.5, zorder=1)
        g = GIN[det]; o8 = g['rho'] > 8
        ax.scatter(g['M'][~o8], g['z'][~o8], s=9, c='#ff4040', edgecolors='w', lw=0.4, zorder=3); ax.scatter(g['M'][o8], g['z'][o8], s=22, marker='D', c='#ff4040', edgecolors='k', lw=0.6, zorder=3)
        ax.scatter([EV['GW150914']['M']], [EV['GW150914']['z']], marker='*', s=70, c='gold', edgecolors='k', lw=0.6, zorder=4)
        ax.scatter([EV['GW231123']['M']], [EV['GW231123']['z']], marker='h', s=50, c='gold', edgecolors='k', lw=0.6, zorder=4)
        M190 = remnant(85.0, 66.0)[0]; ax.axvline(M190, color='m', lw=0.8, ls=':', zorder=2)
        _j = ' ' if compact else '\n'; txt = (f"shown (all of 10 yr): {len(g['rho'])} with SNR$_{{\\rm fo}}>1${_j}(expected {g['N1']:.2g}), {int(o8.sum())} with $>8$\n"
               f"expected $N(\\rho>8)$, 10 yr:{_j}BBH ({A.bbh_tag} model) {fmt_n(e['BBH_PLPP'])}\n"
               f"GW150914 / GW231123: SNR$_{{\\rm fo}}$ {out['events']['GW150914|' + det]:.2g} / {out['events']['GW231123|' + det]:.2g}")
    else:
        lines = []
        for mo, (mk, col, lab) in MK.items():
            v = SIN[(det, mo)]; inn = v['rho'] > 1; d5 = v['pd'] > 0.5; nev = len(inn); sh = np.ones(nev, bool); thin = ''
            if mo in WCAT and nev > NSHOW: kth = int(np.ceil(nev/NSHOW)); sh = (RNG_TJ if det == 'Taiji' else rng).permutation(nev) % kth == 0; thin = f' (1 in {kth} drawn)'
            ax.scatter(v['M'][~inn & sh], v['z'][~inn & sh], s=4, marker=mk, facecolors='none', edgecolors=col, lw=0.4, alpha=0.45, zorder=2)
            if det == 'DECIGO':
                ax.scatter(v['M'][inn & sh], v['z'][inn & sh], s=6, marker=mk, c=col, edgecolors='none', alpha=0.4, zorder=3)
                ax.scatter(v['M'][d5 & sh], v['z'][d5 & sh], s=24, marker=mk, facecolors='none', edgecolors='k', lw=0.5, alpha=0.75, zorder=4)
            else:
                ax.scatter(v['M'][inn & sh], v['z'][inn & sh], s=11, marker=mk, c=col, edgecolors='w', lw=0.4, zorder=3)
                ax.scatter(v['M'][d5 & sh], v['z'][d5 & sh], s=38, marker=mk, facecolors='none', edgecolors='k', lw=0.7, zorder=4)
            lines.append(f"{lab}: {fmt_n(e[mo])}  |  {int(inn.sum())} / {int((v['rho'] > 8).sum())}{thin}")
        if compact: lines = [lines[0] + ';   ' + lines[1]] + lines[2:]
        txt = (f"$N(\\rho>8)$  |  shown SNR$_{{\\rm fo}}>1$ / $>8$" + ('   ' if compact else '\n') + f"({TNOTE_TEX[det]}, one mission shown)\n" + "\n".join(lines))
    xy = (0.97, 0.97, 'right', 'top') if det in GRD else (0.03, 0.03, 'left', 'bottom')
    ax.text(xy[0], xy[1], txt, transform=ax.transAxes, ha=xy[2], va=xy[3], fontsize=5.6, color='k', zorder=5, bbox=dict(boxstyle='round,pad=0.25', fc='w', ec='0.5', alpha=0.85))
    ax.set_xlabel('source-frame $M_f^{\\rm src}$ [$M_\\odot$]')
    if ylab: ax.set_ylabel('redshift $z$')
    ax.set_title(NAMES[det] + f'  (colour: $\\chi_f={ref.chikey:.2f}$)', loc='left'); ax.text(-0.16, 1.05, let, transform=ax.transAxes, fontweight='bold', fontsize=10)
    zlo, zhi = ax.get_ylim(); DLT = [v for v in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0) if Planck18.luminosity_distance(zlo).value/1e3 < v < Planck18.luminosity_distance(zhi).value/1e3]
    sec = ax.twinx(); sec.set_yscale('log'); sec.set_ylim(zlo, zhi); sec.set_yticks([float(z_at_value(Planck18.luminosity_distance, v*u_.Gpc)) for v in DLT])
    sec.set_yticklabels([f'{v:g}' for v in DLT]); sec.minorticks_off()
    if rlab: sec.set_ylabel('$D_L$ [Gpc]')
    return cf
def legend_box(ax, cf, ground_first=True, band=False, cax=None):     # band=True: legend and colour bar as a narrow band over the full figure width (Fig. 8)
    ax.axis('off'); _RL = (' re-formed' if A.reformed else '')
    ax.plot([], [], color='w', lw=1.8, label=f'SNR 8{_RL}, colour-plane spin (face-on)')
    if A.reformed: ax.plot([], [], color='0.55', lw=0.9, label='SNR 8, single reflection')
    ax.plot([], [], color='#ffb000', lw=1.1, ls='--', label='SNR 8, $\\chi_f=0.84$ (ground) / $0.78$ (space)'); ax.plot([], [], color='#ffb000', lw=1.1, ls=':', label='SNR 8, $\\chi_f=0.95$ (space)')
    ax.scatter([], [], s=6, c='k', alpha=0.6, label=f'stellar BBH ({A.bbh_tag}), SNR$_{{\\rm fo}}<1$')
    ax.scatter([], [], marker='*', s=50, c='gold', edgecolors='k', lw=0.6, label='GW150914 ($62\\,M_\\odot$, $z=0.09$, $\\chi_f=0.73$)')
    ax.scatter([], [], marker='h', s=40, c='gold', edgecolors='k', lw=0.6, label='GW231123 ($224\\,M_\\odot$, $z=0.39$, $\\chi_f=0.84$)')
    ax.plot([], [], color='m', ls=':', lw=0.8, label='GW190521-like remnant')
    ax.scatter([], [], s=12, c='#ff4040', edgecolors='w', lw=0.4, label='stellar BBH with SNR$_{\\rm fo}>1$, own spin (diamond: $>8$)')
    for mo, (mk, col, lab) in MK.items(): ax.scatter([], [], s=14, marker=mk, c=col, edgecolors='w', lw=0.5, label=f'MBHB {lab}, one mission, own spin' + (' (subset)' if mo in WCAT else ''))
    ax.scatter([], [], s=40, marker='o', facecolors='none', edgecolors='k', lw=0.8, label='black ring: $P(\\rho>8)>0.5$')
    if band: ax.legend(loc='upper left', mode='expand', ncol=3, fontsize=6.6, facecolor='0.45', framealpha=0.9, frameon=True, labelcolor='w', bbox_to_anchor=(0.0, 0.0, 1.0, 1.0), borderaxespad=0.0, columnspacing=1.4, handlelength=2.2, labelspacing=0.35)
    else: ax.legend(loc='upper left', fontsize=6.1, facecolor='0.45', framealpha=0.9, frameon=True, labelcolor='w', bbox_to_anchor=(-0.05, 1.05))
    if cax is None: cax = ax.inset_axes([0.05, 0.06, 0.9, 0.05])
    TK = [1, 8, 100, 1000, 1e4]; cb = fig.colorbar(cf, cax=cax, orientation='horizontal', ticks=TK); cb.ax.set_xticklabels([f'{v:g}' for v in TK], fontsize=6.5)
    _cl = 'optimal face-on SNR, Boltzmann' + (' re-formed (' + A.gain_stat + ' over $\\phi_0$)' if A.reformed else ' survivor')
    if band: cax.text(-0.025, 0.5, _cl, transform=cax.transAxes, ha='right', va='center', fontsize=7.5)     # label left of the bar: the band stays narrow
    else: cb.set_label(_cl, fontsize=7)
# Fig. 8: three rows of two panels (ET-D, CE; LISA, Taiji; TianQin, DECIGO) under a narrow band with the legend and the colour bar.
# Sizes in inches; the height is limited by the page (full-width figure with a long caption).
_W, _H = 8.6, 7.72; fig = plt.figure(figsize=(_W, _H))
def _axin(x, y, w, h): return fig.add_axes([x/_W, y/_H, w/_W, h/_H])
_pw, _ph, _x0, _x1 = 3.125, 1.58, 0.75, 4.825; _y3 = 0.45; _y2 = _y3 + _ph + 0.36; _y1 = _y2 + _ph + 0.66; _yc = _y1 + _ph + 0.50; _yl = _yc + 0.20     # rows 2 and 3 share the mass axis
axs = {(i_, j_): _axin((_x0, _x1)[j_], (_y1, _y2, _y3)[i_], _pw, _ph) for i_ in range(3) for j_ in range(2)}
axL = _axin(_x0 - 0.45, _yl, _x1 + _pw - _x0 + 0.9, _H - 0.03 - _yl); caxB = _axin(_x1 - 0.6, _yc, _pw + 0.6, 0.10)
# drawing order keeps the random thinning of the earlier panels unchanged (Taiji last); the letters follow the layout
order = [('ET-D', axs[0, 0], 'a'), ('CE', axs[0, 1], 'b'), ('LISA', axs[1, 0], 'c'), ('TianQin', axs[2, 0], 'e'), ('DECIGO', axs[2, 1], 'f'), ('Taiji', axs[1, 1], 'd')]
for det, ax, let in order: cf = panel(ax, det, let, ylab=(ax in (axs[0, 0], axs[1, 0], axs[2, 0])), rlab=(ax in (axs[0, 1], axs[1, 1], axs[2, 1])), compact=True)
for ax in (axs[1, 0], axs[1, 1]): ax.set_xlabel(''); ax.tick_params(labelbottom=False)
legend_box(axL, cf, band=True, cax=caxB); fig.savefig(f'{FIG}/fig5_waterfall_population.png', dpi=200, bbox_inches='tight'); plt.close(fig)
fig, axs = plt.subplots(1, 3, figsize=(13.0, 3.8)); fig.subplots_adjust(wspace=0.5)
for k, det in enumerate(('aLIGO design', 'A+')): cf = panel(axs[k], det, 'ab'[k], ylab=(k == 0))
legend_box(axs[2], cf); fig.savefig(f'{FIG}/fig_waterfall_2G.png', dpi=200, bbox_inches='tight'); plt.close(fig)
print('->', f'{FIG}/fig5_waterfall_population.png', f'{FIG}/population_rates.json')
try:
    import resource; print('peak RSS [GB]:', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1e9 if sys.platform == 'darwin' else 1e6), 2))
except Exception: pass
