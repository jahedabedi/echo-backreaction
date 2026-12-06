"""Spin interpolation across the transition 0.78 < chi_f < 0.84: single-reflection SNR and re-formed gain of the generic templates
against the ln-linear interpolation between their neighbours (drop-one test) and between the two templates of the earlier grid (0.78, 0.84).
Run from code/:  python checks/spin_transition_check.py   ->  checks/evidence/spin_transition_templates.json"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath('population_rates.py')); sys.path.insert(0, HERE)
import echo_common as ec
from pycbc.waveform import get_td_waveform
from astropy.cosmology import Planck18
PS = ec.all_psds(HERE)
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
        if True:
            g = json.load(open(gp)); G = np.array(g['gain_boltzmann']); self.GM = np.array(g['M_grid']); self.Gtab = G; self.phi0 = np.array(g['phi0'])   # G(M, phi0) on the phase grid of reformed_cavity.py
            st = g.get('gain_boltzmann_stats'); self.gstat = {k_: np.array(st[k_]) for k_ in ('min', 'median', 'max')} if st else {'min': G.min(1), 'max': G.max(1), 'median': np.median(G, 1)}
            self.gain = self.gstat['median']                  # statistic over phi0 at each mass: single-source quantities (reach, reference events, colour planes) and the cross-check counts
    def survivor(self, M_src):
        Mp = M_src*self.ratio; br = ec.backreaction_net(self.prm, Mp, self.chif, self.Efrac, self.JE, 1.0)   # M_src: remnant mass of the source; Mp: its settled mass
        return self.N1*np.exp(-2j*self.kf*ec.wall_rstar(Mp, self.chif))*ec.window(self.kf, br['kc'])*(-2/self.wf**2)
    def snr(self, H, M_det, D_L, det):
        return ec.snr(H, self.wf, M_det*self.ratio, D_L, *PS[det], 0.5 if det in ec.SPACE else 0.25, self.sc, self.Mf, D_ref=self.Dref)
    def G(self, M):
        if self.gain is None: return np.ones_like(np.asarray(M, float))
        return np.interp(np.log(np.clip(M*self.ratio, self.GM[0], self.GM[-1])), np.log(self.GM), self.gain)

names = ['T_chi0p73', 'T_chi0p78', 'T_chi0p795', 'T_chi0p81', 'T_chi0p825', 'T_chi0p84', 'T_chi0p90']
T = {n: Template(f'../runs/{n}') for n in names}; chi = {n: T[n].chif for n in names}
def rho(t, det, M, z): return t.snr(t.survivor(float(ec.wall_mass_from_source(M, z))), (1 + z)*M, float(Planck18.luminosity_distance(z).value), det)*(0.2222/t.eta)
cases = (('CE', 300, 0.3), ('ET-D', 1000, 0.3), ('DECIGO', 1e4, 3.0), ('DECIGO', 1e5, 3.0), ('LISA', 1e6, 2.0), ('LISA', 1e7, 2.0), ('Taiji', 1e6, 2.0), ('TianQin', 1e6, 2.0))
R = {(n, c): rho(T[n], *c) for n in names for c in cases}
def MW(c): return float(ec.wall_mass_from_source(c[1], c[2]))      # mass in the surface logarithm of a case (det, M_src, z)
def g(n, M, st): return float(np.interp(np.log(M), np.log(T[n].GM), T[n].gstat[st]))
out = dict(chi=chi, drop_one={}, coarse={}, cases=[list(c) for c in cases], rho_surv_over_chi0p78={n: [R[(n, c)]/R[('T_chi0p78', c)] for c in cases] for n in names})
def interp(n, lo, hi, c, st=None):
    w = (chi[n] - chi[lo])/(chi[hi] - chi[lo]); f = (lambda m: np.log(R[(m, c)])) if st is None else (lambda m: np.log(g(m, MW(c), st))); return float(np.exp((1 - w)*f(lo) + w*f(hi)))
print('chi_f:', {n: round(v, 4) for n, v in chi.items()})
print('rho_surv relative to T_chi0p78:'); 
for c in cases: print('  ', c, ' '.join(f"{n[6:]}:{R[(n, c)]/R[('T_chi0p78', c)]:.3f}" for n in names))
print('median gain at these masses:')
for c in cases[:1] + cases[3:5]: print('  ', c, ' '.join(f"{n[6:]}:{g(n, MW(c), 'median'):.3f}/{g(n, MW(c), 'min'):.2f}/{g(n, MW(c), 'max'):.2f}" for n in names))
for i in range(1, len(names) - 1):
    n, lo, hi = names[i], names[i - 1], names[i + 1]
    r = [R[(n, c)]/interp(n, lo, hi, c) for c in cases]; gm = [g(n, MW(c), 'median')/interp(n, lo, hi, c, 'median') for c in cases]
    out['drop_one'][n] = dict(neighbours=[lo, hi], rho_true_over_interp=[min(r), max(r)], gain_median_true_over_interp=[min(gm), max(gm)], total=[min(a*b for a, b in zip(r, gm)), max(a*b for a, b in zip(r, gm))])
    print(f"drop {n}: rho true/interp {min(r):.3f}-{max(r):.3f}, median gain {min(gm):.3f}-{max(gm):.3f}, product {out['drop_one'][n]['total'][0]:.3f}-{out['drop_one'][n]['total'][1]:.3f}")
for n in ('T_chi0p795', 'T_chi0p81', 'T_chi0p825'):
    r = [R[(n, c)]/interp(n, 'T_chi0p78', 'T_chi0p84', c) for c in cases]; gm = [g(n, MW(c), 'median')/interp(n, 'T_chi0p78', 'T_chi0p84', c, 'median') for c in cases]
    out['coarse'][n] = dict(rho_true_over_interp=[min(r), max(r)], gain_median_true_over_interp=[min(gm), max(gm)], total=[min(a*b for a, b in zip(r, gm)), max(a*b for a, b in zip(r, gm))])
    print(f"old grid (0.78-0.84) at {n}: rho true/interp {min(r):.3f}-{max(r):.3f}, median gain {min(gm):.3f}-{max(gm):.3f}, product {out['coarse'][n]['total'][0]:.3f}-{out['coarse'][n]['total'][1]:.3f}")
json.dump(out, open('checks/evidence/spin_transition_templates.json', 'w'), indent=1)
