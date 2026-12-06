#!/usr/bin/env python
"""
kerr_echo_pipeline.py  --  Ingoing ringdown packets in Kerr and Boltzmann-reflectivity echoes
================================================================================================
Stages:
  1. IMR waveform (pycbc; default IMRPhenomT, whose l=m=2 ringdown decays smoothly to numerical zero 527 M after the peak;
     SEOBNRv4 data stop abruptly 125 M after the peak), remnant (M_f, chi_f), Kerr QNM (qnm package), ringdown fit.
  2. 1+1 time-domain s=-2 Teukolsky equation (frozen spheroidal eigenvalue) in Phi = r R / Delta^2,
     one-way (TF/SF) injection of a co-rotating WKB ingoing packet shaped by the ringdown psi4 profile.
  3. Frequency-domain Teukolsky solver, asymptotic (infinity) and Frobenius (horizon) series,
     Sasaki-Nakamura conversion, exact barrier reflection from inside with phase, greybody factor.
  4. Boltzmann wall  R = exp(-|w - m Omega_H| / (2 T_H)) e^{i phi0}  at the Planckian distance
     (Delta t_echo = 4 M (1 + 1/sqrt(1-chi^2)) ln(M/M_Pl)), echo transfer function, time-domain echoes,
     joined IMR + echo template (h+, hx), detectability in aLIGO / ET / CE / LISA.
Units: G = c = 1, lengths/times in units of M_f unless stated. Field conventions:
  Phi(t) ~ e^{-i w t}; spectra  F(w) = int Phi(t) e^{+i w t} dt ;  h = h_+ - i h_x ;  r psi4 = (1/2) d^2(r h)/dt^2.
  7. Frequency-dependent backreaction and survivor detectability (delegates to backreaction_detectability.py).
Requirements: numpy scipy sympy pycbc lalsuite qnm matplotlib.  Run:  python kerr_echo_pipeline.py [--quick]
"""
import os, sys, json, time, pickle, csv, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
warnings.filterwarnings('ignore')
QUICK = '--quick' in sys.argv
import argparse
_ap = argparse.ArgumentParser(add_help=False); _ap.add_argument('--quick', action='store_true')
_ap.add_argument('--ramp-centre', type=float, default=0.0, help='centre of the raised-cosine turn-on of the ringdown window [M after the |h22| peak]')
_ap.add_argument('--ramp-start', type=float, default=None, help='alternatively: start of the ramp [M]; overrides --ramp-centre')
_ap.add_argument('--ramp-length', type=float, default=8.0, help='ramp length [M]')
_ap.add_argument('--out', default='out')
_ap.add_argument('--drs', type=float, default=None, help='time-domain grid spacing in r* [M] (default 0.05)')
_ap.add_argument('--td-domain', type=float, nargs=2, default=None, help='time-domain r* range [M] (default -150 350)')
_ap.add_argument('--barrier-dw', type=float, default=None, help='coarse barrier grid step in M omega (default 0.005)')
_ap.add_argument('--barrier-dk', type=float, default=None, help='dense barrier sampling step around k=0 in M k (default 0.001, over |k|<=0.02)')
_ap.add_argument('--barrier-rsmax', type=float, default=1500.0, help='outer start of the up-solution integration [M]')
_ap.add_argument('--barrier-rsdec', type=float, default=-6.0, help='decomposition point of the up solution against the Frobenius basis [M]')
_ap.add_argument('--dw', type=float, default=1e-4, help='frequency step of the interpolated spectra [1/M]')
_ap.add_argument('--remnant-mass', type=float, default=None, help='override M_f [Msun] (post-absorption bracket)')
_ap.add_argument('--remnant-chi', type=float, default=None, help='override chi_f (post-absorption bracket)')
_ap.add_argument('--approximant', default='IMRPhenomT', help='pycbc time-domain IMR approximant for the l=m=2 source (default IMRPhenomT)')
_ap.add_argument('--mode-file', default=None, help='npz from make_modes.py (h_l_m arrays, t in s with 0 at the |h22| peak); with --ell/--emm the source is that single mode')
_ap.add_argument('--ell', type=int, default=2); _ap.add_argument('--emm', type=int, default=2)
_ap.add_argument('--probe-rstar', type=float, default=None, help='horizon-side probe / SN normalisation point [M] (default -20; -100 for m=0)')
_ap.add_argument('--source', type=float, nargs=5, default=None, metavar=('M1', 'M2', 'S1Z', 'S2Z', 'DMPC'), help='source-frame masses [Msun], aligned spins, luminosity distance [Mpc] (default GW150914-like 36 29 0.3 -0.1 410)')
_ap.add_argument('--redshift', type=float, default=None, help='source redshift: the waveform, the Kerr quantities and the Planck-wall logarithm use the detector-frame masses (1+z) m (default: 0.09 for the default GW150914-like source, 0 with --source)')
_ap.add_argument('--f-lower', type=float, default=20.0, help='starting frequency of the IMR waveform [Hz]')
_ap.add_argument('--reuse-barrier', action='store_true', help='load OUT/barrier_grid.pkl if it exists and its frequency grid is identical (barrier data do not depend on the normalisation)')
_ap.add_argument('--lam-omega', type=float, default=None, help='freeze the spheroidal eigenvalue of the 1+1 evolution at this M omega instead of Re omega_lmn (test)')
_ap.add_argument('--skip-stages', action='store_true', help='skip stages 7-8 (single-mode runs; survivors from modes_survivor.py)')
_ap.add_argument('--absorbing-hole', action='store_true', help='the hole of this run (M_f, chi_f, or --remnant-mass/--remnant-chi) is the hole BEFORE absorption: packet normalised on it, forward equal-area mapping, no progenitor (bracket runs I0, IG); default: the hole is the settled remnant and its progenitor is solved for (echo_common.progenitor)')
_ap.add_argument('--progenitor-of', default=None, metavar='RUN', help='take the progenitor (M_i, chi_i, eps_E cap) from the settled-remnant run RUN instead of solving for it (single-mode runs: the progenitor is fixed by the l=m=2 packet)')
_ap.add_argument('--chi-max', type=float, default=0.998, help='largest admissible progenitor spin (sub-extremality cap of eps_E)')
_ap.add_argument('--post-absorption-of', default=None, metavar='RUN', help='LEGACY (earlier bookkeeping, M_f = hole before absorption): evaluate barrier, threshold, Boltzmann factor and surface on the hole AFTER absorbing the packet of RUN (a finished pre-absorption run with the same source); the equal-area mapping (k_c) of that absorption is stored for all downstream scripts')
ARGS, _unknown = _ap.parse_known_args()
if __name__ == '__main__' and ('-h' in sys.argv or '--help' in sys.argv): _ap.print_help(); sys.exit(0)
if __name__ == '__main__' and [u for u in _unknown if u.startswith('-')]: sys.exit(f'kerr_echo_pipeline.py: unknown option(s) {_unknown}; see --help')   # harnesses that exec the header (greybody_td_test.py) pass their own options
OUT = ARGS.out; os.makedirs(OUT, exist_ok=True)
# astropy/numba caches must be writable (e.g. read-only home directories)
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache'), ('NUMBA_CACHE_DIR', 'numba_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
import numba; numba.config.CACHE_DIR = os.path.abspath('numba_cache')
import sympy as sp
from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.optimize import brentq, least_squares
from scipy.interpolate import CubicSpline
from sympy.physics.wigner import wigner_3j
import qnm
from pycbc.waveform import get_td_waveform
from pycbc import conversions as cv
import pycbc.psd as ppsd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

MSUN_S = 4.925491025543576e-06; Msun = 1.98847e30
G_SI, c_SI, hbar = 6.6743e-11, 2.99792458e8, 1.054571817e-34; M_Pl = np.sqrt(hbar*c_SI/G_SI)

# ----------------------------------------------------------------------------------------------
# 1. Source, remnant, QNM
# ----------------------------------------------------------------------------------------------
m1, m2, s1z, s2z, dist = 36.0, 29.0, 0.3, -0.1, 410.0            # default source: GW150914-like, source-frame masses 36 + 29 Msun at z = 0.09 (410 Mpc)
Z_DEFAULT = 0.09
if ARGS.source is not None: m1, m2, s1z, s2z, dist = ARGS.source
ZSRC = ARGS.redshift if ARGS.redshift is not None else (Z_DEFAULT if ARGS.source is None else 0.0); m1, m2 = m1*(1 + ZSRC), m2*(1 + ZSRC)      # detector-frame masses
dt_s = 1/16384
APPROX = ARGS.approximant
hp, hc = get_td_waveform(approximant=APPROX, mass1=m1, mass2=m2, spin1z=s1z, spin2z=s2z,
                         distance=dist, inclination=0.0, coa_phase=0.0, delta_t=dt_s, f_lower=ARGS.f_lower)
h_ = hp.numpy() - 1j*hc.numpy(); t_ = hp.sample_times.numpy(); ip = np.argmax(np.abs(h_))
ELL, EMM = ARGS.ell, ARGS.emm; MODE_RUN = ARGS.mode_file is not None
if MODE_RUN:   # single (l, m) mode of a multi-mode model, in units where the (2,2) face-on peak is the same as for the default source
    _md = np.load(ARGS.mode_file); _Y22 = np.sqrt(5/(4*np.pi)); t_ = _md['t']; _h22 = _md['h_2_2']*_Y22; ip = int(np.argmax(np.abs(_h22)))
    h_ = _md[f'h_{ELL}_{EMM}']*_Y22; _sc22 = np.abs(_h22[ip])                          # mode coefficient x Y22(0): strain units of the face-on (2,2) signal
    print(f'[0] mode run ({ELL},{EMM}) from {ARGS.mode_file}: peak |h_lm|/|h_22| = {np.abs(h_).max()/_sc22:.4f}')
Mf = float(cv.final_mass_from_initial(m1, m2, spin1z=s1z, spin2z=s2z))     # keywords! positional = spin1x
chif = float(cv.final_spin_from_initial(m1, m2, spin1z=s1z, spin2z=s2z))
if ARGS.remnant_mass is not None: Mf = ARGS.remnant_mass
if ARGS.remnant_chi is not None: chif = ARGS.remnant_chi
POST = None
if ARGS.post_absorption_of is not None:          # post-absorption evaluation: remnant -> hole after the absorption of RUN's packet (equal-area mapping of RUN)
    import echo_common as _ec
    _P0 = json.load(open(f'{ARGS.post_absorption_of}/params.json')); _B0 = json.load(open(f'{ARGS.post_absorption_of}/params_for_backreaction.json'))
    assert 'pre_absorption_mapping' not in _B0, 'RUN must be a pre-absorption run'
    assert abs(_P0['Mf']/Mf - 1) < 1e-6 and abs(_P0['chif'] - chif) < 1e-6, (f'source of {ARGS.post_absorption_of} differs from this one', _P0['Mf'], Mf, _P0['chif'], chif)
    _br0 = _ec.backreaction_net(_B0, Mf, chif, _P0['E_RD_phys_Msun']/Mf, _B0['J_over_E_spectral'], 1.0, M_wall_msun=_ec.wall_mass(Mf, ZSRC))
    POST = dict(run=ARGS.post_absorption_of, M_pre_msun=Mf, chi_pre=chif, E_frac_pre=_P0['E_RD_phys_Msun']/Mf, J_over_E_pre=_B0['J_over_E_spectral'], net_frac_pre=_B0.get('E_net_over_gross', 1.0),
                M_wall_pre_msun=_ec.wall_mass(Mf, ZSRC), ratio=1 + _br0['dM'], chi_post=_br0['chi_new'], Lstar_pre_units=_br0['Lstar'], kc_pre_units=_br0['kc'], mOmH_pre_units=_br0['mOmH'], mOmH_post_pre_units=_br0['mOmH_new'])
    Mf, chif = Mf*(1 + _br0['dM']), float(_br0['chi_new'])
    print(f"[0] post-absorption evaluation of {ARGS.post_absorption_of}: M_f {POST['M_pre_msun']:.4f} -> {Mf:.4f} Msun (ratio {POST['ratio']:.5f}), chi_f {POST['chi_pre']:.5f} -> {chif:.5f}; k_c = {POST['kc_pre_units']:.5f}/M_pre kept from that absorption")
Mf_s = Mf*MSUN_S; tau_ = (t_ - t_[ip])/Mf_s; sc = np.abs(h_[ip]) if not MODE_RUN else _sc22; hn = h_/sc
M, a, m, s = 1.0, chif, EMM, -2
tau_pk = float(tau_[np.argmax(np.abs(hn))])                                   # peak of this mode relative to the |h22| peak [M]
rp = M + np.sqrt(M**2 - a**2); rm = M - np.sqrt(M**2 - a**2); OmH = a/(2*M*rp)
kappa = (rp - rm)/(2*(rp**2 + a**2)); T_H = kappa/(2*np.pi)
r_ph = 2*M*(1 + np.cos(2/3*np.arccos(-a/M)))                       # prograde equatorial light ring
w220 = qnm.modes_cache(s=-2, l=ELL, m=EMM, n=0)(a=chif)[0]; wR = w220.real      # (l, m, 0) QNM (the name w220 is kept)
def rstar_of_r(rv): return rv + 2*M*rp/(rp-rm)*np.log((rv-rp)/(2*M)) - 2*M*rm/(rp-rm)*np.log((rv-rm)/(2*M))
def r_of_rstar(x_): return rp + np.exp(brentq(lambda y: rstar_of_r(rp+np.exp(y)) - x_, -400, 25))
rs_ph = rstar_of_r(r_ph)
# ringdown fit (free 1-mode, 30-120 M after peak)
sel = (tau_ >= 30) & (tau_ <= 120); t1 = tau_[sel]; h1 = hn[sel]
mod = lambda p, tt: (p[0]+1j*p[1])*np.exp(-1j*(p[2]-1j*p[3])*tt)
fit = least_squares(lambda p: np.concatenate([(mod(p, t1)-h1).real, (mod(p, t1)-h1).imag]), [0.1*np.abs(h1[0]), 0, w220.real, -w220.imag], xtol=1e-14, ftol=1e-14)
print(f"[1] M_f={Mf:.3f} Msun chi_f={chif:.4f}  Kerr Mw220={w220:.5f}  fit Mw={fit.x[2]:.5f}-{fit.x[3]:.5f}i  T_H={T_H:.5f}/M  mOmH={m*OmH:.4f}")
print(f"[1] approximant {APPROX}: data end {tau_[np.nonzero(np.abs(hn) > 0)[0][-1]]:.1f} M after the peak, |h|/|h|_peak there {np.abs(hn[np.nonzero(np.abs(hn) > 0)[0][-1]]):.1e}")

# spheroidal eigenvalue (Teukolsky convention; qnm's A is the same) via spin-weighted spherical basis
def cos_matrix(s_, m_, lmin, lmax):
    ls = list(range(lmin, lmax+1)); n = len(ls); C1 = np.zeros((n, n)); C2 = np.zeros((n, n))
    def P(lp, l, L): return float(sp.N((-1)**(m_+s_)*np.sqrt((2*l+1)*(2*lp+1))*wigner_3j(l, L, lp, -m_, 0, m_)*wigner_3j(l, L, lp, s_, 0, -s_)))
    for i, lp in enumerate(ls):
        for j, l in enumerate(ls):
            C1[i, j] = P(lp, l, 1); C2[i, j] = (1.0 if lp == l else 0.0)/3 + 2*P(lp, l, 2)/3
    return np.array(ls), C1, C2
ls, C1, C2 = cos_matrix(s, m, max(2, abs(m)), 12); D = np.diag([l*(l+1) - s*(s+1) for l in ls]).astype(complex); A_SPH0 = ELL*(ELL+1) - s*(s+1)
def lam_of_w(w):            # Teukolsky lambda = A + a^2 w^2 - 2 a m w, real for real w
    aw = a*w; ev = np.linalg.eigvals(D - aw**2*C2 + 2*aw*s*C1); A_ = np.sort(ev.real)[ELL - max(2, abs(m))]      # l-th eigenvalue (continuous in a w)
    return A_ + aw**2 - 2*a*m*w
lamR = lam_of_w(wR if ARGS.lam_omega is None else ARGS.lam_omega)
def TS_const2(lam, w): return ((lam+2)**2 + 4*a*w*m - 4*a**2*w**2)*(lam**2 + 36*a*w*m - 36*a**2*w**2) + (2*lam+3)*(96*a**2*w**2 - 48*a*w*m) + 144*w**2*(M**2 - a**2)
eps_H = np.sqrt(M**2 - a**2)/(4*M*rp)
def alpha_H(w):             # Teukolsky-Press horizon flux factor: dE_H/dw ∝ alpha |Z_H|^2/(4 pi w^2)
    w = np.atleast_1d(w); k = w - m*OmH; lam = np.array([lam_of_w(x) for x in w])
    return 256*(2*M*rp)**5*k*(k**2 + 4*eps_H**2)*(k**2 + 16*eps_H**2)*w**3/TS_const2(lam, w)

# ----------------------------------------------------------------------------------------------
# 2. 1+1 Teukolsky equation for Phi = r R / Delta^2 (sympy derivation) and time-domain solver
# ----------------------------------------------------------------------------------------------
r, a_, M_, lam_, m_, w_ = sp.symbols('r a M lambda m omega'); tsym = sp.symbols('t')
Delta = r**2 - 2*M_*r + a_**2
Phi = sp.Function('Phi'); P = Phi(tsym, r); R = Delta**2*P/r
expr = Delta**(-s)*sp.diff(Delta**(s+1)*sp.diff(R, r), r) + (-(r**2+a_**2)**2*sp.diff(R, tsym, 2) - 2*sp.I*a_*m_*(r**2+a_**2)*sp.diff(R, tsym)
        + a_**2*m_**2*R + 2*s*(r-M_)*(r**2+a_**2)*sp.diff(R, tsym) + 2*sp.I*s*(r-M_)*a_*m_*R)/Delta - 4*s*r*sp.diff(R, tsym) - lam_*R
expr = sp.expand(expr*r/Delta**2)
Ptt, Pt, Prr, Pr = sp.diff(P, tsym, 2), sp.diff(P, tsym), sp.diff(P, r, 2), sp.diff(P, r)
co = {nm: sp.simplify(expr.coeff(dd)) for nm, dd in [('tt', Ptt), ('t', Pt), ('rr', Prr), ('r', Pr)]}
co['0'] = sp.simplify(sp.expand(expr - sum(co[nm]*dd for nm, dd in [('tt', Ptt), ('t', Pt), ('rr', Prr), ('r', Pr)])).coeff(P))
fS = (r**2+a_**2)/Delta; fp = sp.diff(fS, r); ctt = co['tt']
A_s = sp.simplify(-(co['rr']*fp + co['r']*fS)/ctt)      # chain rule: Phi_rr = f^2 Phi_** + f_r Phi_*
A_t = sp.simplify(-co['t']/ctt); A_0 = sp.simplify(-co['0']/ctt)
fAs = sp.lambdify((r, a_, M_), A_s, 'numpy'); fAt = sp.lambdify((r, a_, M_, m_), A_t, 'numpy'); fA0 = sp.lambdify((r, a_, M_, m_, lam_), A_0, 'numpy')
# grid
rs_min, rs_max_td, drs = (-150.0, 350.0, 0.05) if not QUICK else (-120.0, 250.0, 0.1)
if ARGS.drs is not None: drs = ARGS.drs
if ARGS.td_domain is not None: rs_min, rs_max_td = ARGS.td_domain
rs = np.arange(rs_min, rs_max_td + drs/2, drs); N = len(rs); rg = np.array([r_of_rstar(x) for x in rs])
As = fAs(rg, a, M).astype(complex); At = fAt(rg, a, M, m).astype(complex); A0 = fA0(rg, a, M, m, lamR).astype(complex)
assert abs(As[0] + At[0] + 2j*m*OmH) < 1e-8          # horizon limit check
g_in = (As + At)/2; g_out = (At - As)/2
I_in = cumulative_trapezoid(g_in, rs, initial=0.0); I_out = cumulative_trapezoid(g_out, rs, initial=0.0)
def D1(u):
    d = np.empty_like(u); d[2:-2] = (u[:-4] - 8*u[1:-3] + 8*u[3:-1] - u[4:])/(12*drs)
    d[1] = (u[2]-u[0])/(2*drs); d[-2] = (u[-1]-u[-3])/(2*drs); d[0] = (-3*u[0]+4*u[1]-u[2])/(2*drs); d[-1] = (3*u[-1]-4*u[-2]+u[-3])/(2*drs); return d
def D2(u):
    d = np.empty_like(u); d[2:-2] = (-u[:-4] + 16*u[1:-3] - 30*u[2:-2] + 16*u[3:-1] - u[4:])/(12*drs**2)
    d[1] = (u[0]-2*u[1]+u[2])/drs**2; d[-2] = (u[-3]-2*u[-2]+u[-1])/drs**2; d[0] = d[1]; d[-1] = d[-2]; return d
dt = 0.5*drs
def KO(u, eps=0.02):
    d = np.zeros_like(u); d[2:-2] = u[:-4] - 4*u[1:-3] + 6*u[2:-2] - 4*u[3:-1] + u[4:]; return -eps/16.0*d/dt
def rhs(t, y, src):
    Ph, Pi = y; Ps = D1(Ph); Pss = D2(Ph)
    dPh = Pi + KO(Ph); dPi = Pss + As*Ps + At*Pi + A0*Ph + KO(Pi)
    if src is not None: dPi = dPi + src(t)
    dPh[0] = Ps[0] - 1j*m*OmH*Ph[0]; dPi[0] = D1(Pi)[0] - 1j*m*OmH*Pi[0]      # co-rotating ingoing BC
    dPh[-1] = -Ps[-1]; dPi[-1] = -D1(Pi)[-1]                                  # Sommerfeld
    return np.array([dPh, dPi])
def evolve(T, src=None, probes=(), inc_tot=None, frame_dt=None):
    nsteps = int(round(T/dt)); y = np.zeros((2, N), complex); pr = {p: [] for p in probes}; tp = []; frames = []; tfr = []; t = 0.0
    nfr = int(round(frame_dt/dt)) if frame_dt else None
    for n in range(nsteps+1):
        tot = y[0] + (inc_tot(t) if inc_tot is not None else 0); tp.append(t)
        for p in probes: pr[p].append(tot[p])
        if nfr and n % nfr == 0: frames.append(np.abs(tot).astype(np.float32)); tfr.append(t)
        if n == nsteps: break
        k1 = rhs(t, y, src); k2 = rhs(t+dt/2, y+dt/2*k1, src); k3 = rhs(t+dt/2, y+dt/2*k2, src); k4 = rhs(t+dt, y+dt*k3, src)
        y = y + dt/6*(k1 + 2*k2 + 2*k3 + k4); t += dt
    return dict(tp=np.array(tp), probes={p: np.array(v) for p, v in pr.items()}, frames=np.array(frames), tfr=np.array(tfr))
def make_injector(rs_inj, Fprof, direction='in', eps_w=1.0, transport=True):
    """One-way source: total = H*Phi_inc + Phi_sc,  Phi_sc,tt = box(Phi_sc) + H * resid,  resid = box(Phi_inc) - d_t^2 Phi_inc.
    (v4 and earlier had the opposite sign of the source, which flips Phi_sc; see Appendix D of v5.)"""
    i_inj = np.argmin(np.abs(rs - rs_inj))
    if direction == 'in': B = np.exp(-(I_in - I_in[i_inj])) if transport else np.ones(N, complex); Hs = 0.5*(1 - np.tanh((rs-rs_inj)/eps_w)); sgn = +1
    else:                 B = np.exp(I_out - I_out[i_inj]); Hs = 0.5*(1 + np.tanh((rs-rs_inj)/eps_w)); sgn = -1
    dB = D1(B); d2B = D2(B); act = np.nonzero(Hs > 1e-12)[0]; hh = 2e-3
    def fields(t):
        v = t + sgn*(rs[act] - rs_inj); F0 = Fprof(v); F1 = (Fprof(v+hh) - Fprof(v-hh))/(2*hh); F2 = (Fprof(v+hh) - 2*F0 + Fprof(v-hh))/hh**2
        Bl, dBl, d2Bl = B[act], dB[act], d2B[act]
        return Bl*F0, Bl*F1, dBl*F0 + sgn*Bl*F1, d2Bl*F0 + 2*sgn*dBl*F1 + Bl*F2, Bl*F2
    def src(t):
        Ph, Pi, Ps, Pss, Ptt = fields(t); resid = Pss + As[act]*Ps + At[act]*Pi + A0[act]*Ph - Ptt
        S = np.zeros(N, complex); S[act] = +Hs[act]*resid; return S         # L[H Phi_inc + Phi_sc] = 0 requires Phi_sc,tt = box Phi_sc + H (box - d_t^2) Phi_inc
    def inc_tot(t):
        Ph = fields(t)[0]; out = np.zeros(N, complex); out[act] = Hs[act]*Ph; return out
    return src, inc_tot
# ringdown-shaped psi4 profile
wlen = ARGS.ramp_length
tau0 = ARGS.ramp_start if ARGS.ramp_start is not None else ARGS.ramp_centre - wlen/2      # ramp start [M]; default: centred on the |h22| peak -> -4 M
if MODE_RUN: tau0 = tau0 + tau_pk                                                    # single-mode runs: ramp centred on the peak of that mode
print(f'[window] raised-cosine ramp from {tau0:+.1f} M to {tau0+wlen:+.1f} M after the |h22| peak (centre {tau0+wlen/2:+.1f} M)')
cs_re = CubicSpline(tau_, hn.real); cs_im = CubicSpline(tau_, hn.imag)
tau_last = tau_[np.nonzero(np.abs(hn) > 0)[0][-1]]; tau_end = tau_last - 0.5
def endtaper(tau): x = np.clip((tau - (tau_end - 20.0))/20.0, 0, 1); return 0.5 + 0.5*np.cos(np.pi*x)       # 1 -> 0 over the last 20 M of data
def hdd(tau): return (cs_re(tau, 2) + 1j*cs_im(tau, 2))*endtaper(tau)
def window(tau):
    x = np.clip((tau-tau0)/wlen, 0, 1); return np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, 0.5 - 0.5*np.cos(np.pi*x)))
def F_rd(v):
    v = np.asarray(v, float); out = np.zeros(v.shape, complex); ok = (v > tau0) & (v < tau_end)      # tau_end: last non-zero sample of the IMR data (end taper is a no-op for IMRPhenomT, |h| ~ 1e-18 there)
    if ok.any(): out[ok] = 0.5*hdd(v[ok])*window(v[ok])
    return out
def spectrum(tp_, sig, nfac=8):
    dtp = tp_[1]-tp_[0]; n = len(sig)*nfac; w = 2*np.pi*np.fft.fftfreq(n, d=dtp); S = np.fft.fft(sig, n)*dtp; return -w, S
def E_inf(tp_, sig):
    w, S = spectrum(tp_, sig); dw = abs(w[1]-w[0]); ok = np.abs(w) > 1e-3; return np.sum(np.abs(S[ok])**2/w[ok]**2)*dw/(2*np.pi)/(4*np.pi)
def E_hor(tp_, sig):
    w, S = spectrum(tp_, sig); dw = abs(w[1]-w[0]); ok = (w > 0.05) & (w < 3.0)
    return np.sum(alpha_H(w[ok])*np.abs(S[ok]/rp)**2/(4*np.pi*w[ok]**2))*dw/(2*np.pi)
RS_P = ARGS.probe_rstar if ARGS.probe_rstar is not None else (-35.0 if EMM == 0 else -20.0)   # m=0: deeper (low w), but r - r_+ must stay resolvable in double precision
RS_N = RS_P - (15.0 if EMM == 0 else 20.0)
i_far = np.argmin(np.abs(rs - 150)); i_p = np.argmin(np.abs(rs - RS_P)); i_hor = np.argmin(np.abs(rs + 100))
W_LO = min(0.25, max(0.02, m*OmH - 0.10)) if (ELL, EMM) == (2, 2) else (0.0005 if EMM == 0 else max(0.02, min(m*OmH, wR) - 0.18)); W_HI = max(0.75, m*OmH + 0.15, wR + 0.15) if (ELL, EMM) == (2, 2) else wR + 0.25   # (2,2): window follows the threshold and the QNM for any spin
T_td = 320.0
# leak scan
scan = []
for dR in ([-5] if MODE_RUN else ([-1, -2, -5, -10, -20, 'naive'] if not QUICK else [-2, -5])):   # single-mode runs: production depth only
    if dR == 'naive':
        src, inc = make_injector(rs_ph - 5.0, lambda v: F_rd(v - t_shift), 'in', transport=False); rr = evolve(T_td, src=src, probes=(i_far, i_hor, i_p), inc_tot=inc)
        Eh = E_hor(rr['tp'], rr['probes'][i_hor]); El = E_inf(rr['tp'], rr['probes'][i_far]); scan.append(('naive-5', Eh, El, El/Eh)); print(f'[2] naive flat-space ansatz at -5 M: leak fraction={El/Eh:.3e}'); continue
    t_shift = max(0.0, -tau0) + 2.0                                   # delay so that the ramp starts after t=0 on the grid
    F_inj = lambda v: F_rd(v - t_shift)
    src, inc = make_injector(rs_ph + dR, F_inj, 'in')
    rr = evolve(T_td, src=src, probes=(i_far, i_hor, i_p), inc_tot=inc, frame_dt=(1.0 if dR == -5 else None))
    Eh = E_hor(rr['tp'], rr['probes'][i_hor]); El = E_inf(rr['tp'], rr['probes'][i_far])
    scan.append((dR, Eh, El, El/Eh)); print(f"[2] injection {dR:+.0f} M inside light ring: E_H={Eh:.3e} E_leak={El:.3e} leak fraction={El/Eh:.3e}")
    if dR == -5: runA = rr
with open(f'{OUT}/leak_scan.csv', 'w', newline='') as f: csv.writer(f).writerows([('depth_M_or_label', 'E_H', 'E_leak', 'fraction')] + [((-d if not isinstance(d, str) else d), e, l, fr) for d, e, l, fr in scan])
np.savez_compressed(f'{OUT}/td_run.npz', tp=runA['tp'], Phi_far=runA['probes'][i_far], Phi_hor=runA['probes'][i_hor], Phi_p=runA['probes'][i_p], frames=runA['frames'], tfr=runA['tfr'], rstar=rs, rstar_ph=rs_ph, r_ph=r_ph, rs_inj=rs_ph-5.0, t_shift=t_shift, tau0=tau0, wlen=wlen)
PhiA_p = runA['probes'][i_p]; tp = runA['tp']

# ----------------------------------------------------------------------------------------------
# 3. Frequency-domain Teukolsky: asymptotic series, Frobenius horizon basis, SN conversion, barrier
# ----------------------------------------------------------------------------------------------
x = sp.symbols('x', positive=True); y_ = sp.symbols('y')
def taylor_coeffs(fexpr, K):
    ser = sp.series(fexpr, x, 0, K+1).removeO(); return np.array([complex(ser.coeff(x, k)) for k in range(K+1)])
def series_mul(A, B, K):
    out = np.zeros(K+1, complex)
    for i in range(K+1): out[i] = np.sum(A[:i+1]*B[i::-1])
    return out
_tc = {}
def asym_out_coeffs(wv, lamv, K=10):
    """Phi_up = e^{i w r*} sum c_n r^-n  (outgoing at infinity), numeric recursion."""
    KK = 2*K + 12
    if 'q' not in _tc:
        _tc['q'] = taylor_coeffs(sp.together((1-2*M*x+a**2*x**2)/(1+a**2*x**2)), KK)
        _tc['As'] = taylor_coeffs(sp.together(A_s.subs({r: 1/x, a_: a, M_: M})), KK); _tc['At'] = taylor_coeffs(sp.together(A_t.subs({r: 1/x, a_: a, M_: M, m_: m})), KK)
        A0l = A_0.subs({r: 1/x, a_: a, M_: M, m_: m}); _tc['A00'] = taylor_coeffs(sp.together(A0l.subs(lam_, 0)), KK); _tc['A01'] = taylor_coeffs(sp.together(sp.diff(A0l, lam_)), KK)
    q = _tc['q']; A0x = _tc['A00'] + lamv*_tc['A01']; iw = 1j*wv
    c1 = 2*iw*np.eye(1, KK+1, 0)[0] + _tc['As']; c0 = iw*_tc['As'] - 1j*wv*_tc['At'] + A0x
    def apply_op(nexp):
        mono = np.zeros(KK+1, complex); mono[nexp] = 1.0
        us = np.zeros(KK+1, complex); us[nexp+1:] = -nexp*q[:KK-nexp]
        dus = np.zeros(KK+1, complex); dus[:-1] = us[1:]*np.arange(1, KK+1)
        tmp = series_mul(q, dus, KK); uss = np.zeros(KK+1, complex); uss[2:] = -tmp[:KK-1]
        return uss + series_mul(c1, us, KK) + series_mul(c0, mono, KK)
    ops = [apply_op(n) for n in range(K+1)]; c = np.zeros(K+1, complex); c[0] = 1
    for n in range(1, K+1): c[n] = -sum(c[j]*ops[j][n+1] for j in range(n))/ops[n][n+1]
    return c
# Frobenius basis about r+ for the ODE in r:  Phi_rr + P Phi_r + Q Phi = 0  ->  y^2 Phi'' + y p(y) Phi' + q(y) Phi = 0
P_expr = sp.together(fS*A_s - sp.diff(fS, r)/fS); Q_expr = sp.together(fS**2*(w_**2 - sp.I*w_*A_t + A_0))
subsN = {a_: a, M_: M, m_: m}
P_y = sp.together((y_*P_expr.subs(subsN)).subs(r, rp+y_)); Q_y = sp.together((y_**2*Q_expr.subs(subsN)).subs(r, rp+y_))
numP, denP = sp.fraction(sp.cancel(P_y)); numQ, denQ = sp.fraction(sp.cancel(Q_y))
cP_num = [complex(c) for c in sp.Poly(numP, y_).all_coeffs()[::-1]]; cP_den = [complex(c) for c in sp.Poly(denP, y_).all_coeffs()[::-1]]
cQ_num_f = sp.lambdify((w_, lam_), sp.Poly(numQ, y_).all_coeffs()[::-1], 'numpy'); cQ_den_f = sp.lambdify((w_, lam_), sp.Poly(denQ, y_).all_coeffs()[::-1], 'numpy')
KF = 18
def series_div(num, den, K):
    num = np.array(num, complex); den = np.array(den, complex); out = np.zeros(K+1, complex)
    tn, td = 1e-9*np.abs(num).max(), 1e-9*np.abs(den).max()                     # leading coefficients that should vanish exactly (Delta = y (y + r+ - r-)) survive sympy's float cancel as ~1e-16 residues for some spins
    while abs(den[0]) <= td and abs(num[0]) <= tn: num = num[1:]; den = den[1:]
    assert abs(den[0]) > td, 'series_div: vanishing leading denominator'
    for n in range(K+1):
        acc = num[n] if n < len(num) else 0
        for j in range(1, min(n, len(den)-1)+1): acc -= den[j]*out[n-j]
        out[n] = acc/den[0]
    return out
P_c = series_div(cP_num, cP_den, KF)
def frob_solution(nu, p, q, K):
    b = np.zeros(K+1, complex); b[0] = 1
    for n in range(1, K+1):
        b[n] = -sum((p[j]*(n-j+nu) + q[j])*b[n-j] for j in range(1, n+1))/((n+nu)*(n+nu-1) + p[0]*(n+nu) + q[0])
    return b
def horizon_basis(wv, lamv):
    q = series_div(np.array(cQ_num_f(wv, lamv), complex), np.array(cQ_den_f(wv, lamv), complex), KF); k = wv - m*OmH
    nus = np.roots([1, P_c[0]-1, q[0]]); cp = 2*M*rp/(rp-rm)
    nu_in = nus[np.argmin(np.abs(nus - (-1j*k*cp)))]; nu_out = nus[np.argmin(np.abs(nus - (1j*k*cp - 2)))]
    return (nu_in, frob_solution(nu_in, P_c, q, KF)), (nu_out, frob_solution(nu_out, P_c, q, KF)), k
def state_at(rs_val, nu, b, wv, lamv):
    rv = r_of_rstar(rs_val); yv = rv - rp; n = np.arange(len(b)); Dl = rv**2 - 2*M*rv + a**2
    return np.sum(b*yv**(n+nu)), np.sum(b*(n+nu)*yv**(n+nu-1))*Dl/(rv**2+a**2)
# Sasaki-Nakamura transformation  X = sqrt(r^2+a^2) r^2 J- J- (R/r^2),  J- = d/dr - i K/Delta
Rs, Rp, Rpp = sp.symbols('R R_r R_rr'); Rf = sp.Function('Rf')(r); Kf = (r**2+a_**2)*w_ - a_*m_
Jm = lambda g: sp.diff(g, r) - sp.I*Kf/Delta*g
Xexpr = (sp.sqrt(r**2+a_**2)*r**2*Jm(Jm(Rf/r**2))).subs({sp.Derivative(Rf, (r, 2)): Rpp, sp.Derivative(Rf, r): Rp}).subs(Rf, Rs)
X_fun = sp.lambdify((r, Rs, Rp, Rpp, a_, M_, m_, w_), Xexpr, 'numpy')
Ph, Phr, Phrr = sp.symbols('Ph Ph_r Ph_rr'); Pf = sp.Function('Pf')(r); Rof = Delta**2*Pf/r
R_funs = [sp.lambdify((r, Ph, Phr, Phrr, a_, M_), e.subs({sp.Derivative(Pf, (r, 2)): Phrr, sp.Derivative(Pf, r): Phr}).subs(Pf, Ph), 'numpy') for e in (Rof, sp.diff(Rof, r), sp.diff(Rof, r, 2))]
def X_of_state(rs_val, Phi_v, Phis_v, wv, lamv):
    rv = r_of_rstar(rs_val); Dl = rv**2 - 2*M*rv + a**2; fv = (rv**2+a**2)/Dl; fpv = 2*rv/Dl - (rv**2+a**2)*(2*rv-2*M)/Dl**2
    Q = wv**2 - 1j*wv*fAt(rv, a, M, m) + fA0(rv, a, M, m, lamv); Phiss = -fAs(rv, a, M)*Phis_v - Q*Phi_v
    Phr_v = fv*Phis_v; Phrr_v = fv**2*Phiss + fpv*Phis_v
    Rv, Rrv, Rrrv = [g(rv, Phi_v, Phr_v, Phrr_v, a, M) for g in R_funs]; return X_fun(rv, Rv, Rrv, Rrrv, a, M, m, wv)
def barrier(wv, rs_dec=-6.0, rs_max=1500.0, rtol=1e-11):
    """Exact barrier data at real w: Gamma (in-solution), R_in (SN basis, from inside), T (SN out -> psi4 at infinity), A_trans, flux weights."""
    lamv = lam_of_w(wv); (nu_i, b_i), (nu_o, b_o), k = horizon_basis(wv, lamv)
    def odef(x_, yv):
        rv = r_of_rstar(x_); Q = wv**2 - 1j*wv*fAt(rv, a, M, m) + fA0(rv, a, M, m, lamv); return [yv[1], -fAs(rv, a, M)*yv[1] - Q*yv[0]]
    c_out = asym_out_coeffs(wv, lamv); r_max = r_of_rstar(rs_max); xm = 1/r_max; q_ = (1-2*M*xm+a**2*xm**2)/(1+a**2*xm**2)
    u = sum(c_out[n]*xm**n for n in range(len(c_out))); du = sum(-n*c_out[n]*xm**(n+1) for n in range(len(c_out)))
    E = np.exp(1j*wv*rs_max); y0 = np.array([E*u, E*(1j*wv*u + q_*du)], complex)
    s_up = solve_ivp(odef, [rs_max, rs_dec], y0, method='DOP853', rtol=rtol, atol=1e-15); Phi_up, Phis_up = s_up.y[:, -1]
    rs0 = -60.0; yi = np.array([np.exp(-1j*k*rs0), -1j*k*np.exp(-1j*k*rs0)], complex)
    s_in = solve_ivp(odef, [rs0, rs_max], yi, method='DOP853', rtol=rtol, atol=1e-15); Y_out = s_in.y[0, -1]/(E*u)
    al = alpha_H(wv)[0]; Gam = (al/rp**2)/(np.abs(Y_out)**2 + al/rp**2)
    si = state_at(rs_dec, nu_i, b_i, wv, lamv); so = state_at(rs_dec, nu_o, b_o, wv, lamv)
    B_out, B_in = np.linalg.solve(np.array([[so[0], si[0]], [so[1], si[1]]]), [Phi_up, Phis_up])
    def sn_amp(nu, b, sign):
        Phv, Psv = state_at(RS_P, nu, b, wv, lamv); return X_of_state(RS_P, Phv, Psv, wv, lamv)*np.exp(-1j*sign*k*RS_P)
    A1 = sn_amp(nu_i, b_i, -1); A2 = sn_amp(nu_o, b_o, +1)
    Ph40, _ = state_at(RS_N, nu_i, b_i, wv, lamv); n_in = Ph40/np.exp(-1j*k*RS_N); A_trans = A1/n_in
    R_in = (B_in*A1)/(B_out*A2); T = 1.0/(B_out*A2)
    SN_in = R_in/T; SN_out = 1.0/T
    f_in = al/(rp**2*wv**2)/abs(A_trans)**2; f_out = (1.0/wv**2 + f_in*abs(SN_in)**2)/abs(SN_out)**2   # energy conservation of up-solution
    Gam_up = (1.0/wv**2)/(f_out*abs(SN_out)**2)
    return dict(w=wv, k=k, Gamma=Gam, Gamma_up=Gam_up, R_in=R_in, T=T, A_trans=A_trans, f_in=f_in, f_out=f_out)
_bdw = ARGS.barrier_dw if ARGS.barrier_dw is not None else (0.005 if not QUICK else 0.02); _bdk = ARGS.barrier_dk if ARGS.barrier_dk is not None else 0.001
wgrid = np.round(np.arange(W_LO, W_HI + 1e-4, _bdw), 5)
wgrid = np.unique(np.round(np.concatenate([wgrid, m*OmH + np.arange(-0.02, 0.0201 + 1e-12, _bdk)]), 7))
if EMM == 0: wgrid = np.unique(np.round(np.concatenate([wgrid[wgrid >= 0.0005], np.arange(0.0005, 0.0201, 0.0005)]), 7))   # m = 0: threshold at w = 0; w < 0 by symmetry   # dense sampling of the T(k=0) zero (needed for the backreaction survivor)
_BARMETA = dict(chi=round(float(a), 12), ell=int(ELL), emm=int(EMM), rsmax=float(ARGS.barrier_rsmax), rsdec=float(ARGS.barrier_rsdec), dw=_bdw, dk=_bdk, lam_omega=ARGS.lam_omega, code='v5')   # cache key: physical and numerical inputs of the barrier solve
_bp = f'{OUT}/barrier_grid.pkl'; BAR = None
if ARGS.reuse_barrier and os.path.exists(_bp):
    _old = pickle.load(open(_bp, 'rb')); _oldmeta = _old.get('meta') if isinstance(_old, dict) else None; _oldbar = _old.get('bar') if isinstance(_old, dict) else _old
    if _oldmeta == _BARMETA and len(_oldbar) == len(wgrid) and np.allclose([b['w'] for b in _oldbar], wgrid, rtol=0, atol=1e-9): BAR = _oldbar; print(f'[3] reusing {_bp} ({len(BAR)} pts; metadata match)')
    else: print('[3] barrier_grid.pkl does not match the frequency grid or the barrier metadata (spin, mode, boundaries, tolerances); recomputing')
t0 = time.time()
if BAR is None: BAR = [barrier(wv, rs_dec=ARGS.barrier_rsdec, rs_max=max(ARGS.barrier_rsmax, 40.0/wv)) for wv in wgrid]   # asymptotic series needs w r_max >> 1; print(f"[3] barrier grid ({len(wgrid)} pts) in {time.time()-t0:.0f}s; max|Gamma_up-Gamma_in| = {max(abs(b['Gamma_up']-b['Gamma']) for b in BAR):.1e}")
pickle.dump(dict(meta=_BARMETA, bar=BAR), open(f'{OUT}/barrier_grid.pkl', 'wb'))

# ----------------------------------------------------------------------------------------------
# 4. Boltzmann wall, echo transfer function, waveforms
# ----------------------------------------------------------------------------------------------
wg = np.array([b['w'] for b in BAR])
def interp_c(vals, wf):
    vals = np.array(vals); return np.exp(CubicSpline(wg, np.log(np.abs(vals)))(wf) + 1j*CubicSpline(wg, np.unwrap(np.angle(vals)))(wf))
wf = np.arange(W_LO, W_HI + 1e-4, ARGS.dw); wf = wf[(wf >= wgrid[0]) & (wf <= wgrid[-1])]; kf = wf - m*OmH
R_in_f = interp_c([b['R_in'] for b in BAR], wf); Atr_f = interp_c([b['A_trans'] for b in BAR], wf)
Tv = np.array([b['T'] for b in BAR]); T_f = CubicSpline(wg, Tv.real)(wf) + 1j*CubicSpline(wg, Tv.imag)(wf)      # T has a simple zero at k=0: interpolate Re/Im, not log|T|
_fio = np.array([b['f_in']/b['f_out'] for b in BAR]); _okf = np.isfinite(_fio) & (_fio > 0)   # f_in, f_out -> 0 at k = 0 (ratio -> 1): drop a grid point that sits exactly on the threshold if round-off spoils it
sq_fio = np.exp(0.5*CubicSpline(wg[_okf], np.log(_fio[_okf]))(wf)); Gam_f = CubicSpline(wg, [b['Gamma'] for b in BAR])(wf)
w8, I8 = spectrum(tp, PhiA_p, 16); ok8 = (w8 > W_LO - 0.05*(EMM != 0)) & (w8 < W_HI + 0.05); o = np.argsort(w8[ok8])
I_f = CubicSpline(w8[ok8][o], I8[ok8][o].real)(wf) + 1j*CubicSpline(w8[ok8][o], I8[ok8][o].imag)(wf)
I_f = I_f*np.exp(-1j*wf*t_shift)                                     # undo the injection delay so echo times are relative to the |h22| peak
a_in0 = Atr_f*I_f*np.exp(1j*kf*RS_P)                    # SN ingoing amplitude (plane-wave coefficient)
R_B = np.exp(-np.abs(kf)/(2*T_H))                             # Boltzmann amplitude reflectivity
taper = np.ones_like(wf); _w0, _w1 = wf[0], wf[-1]; e1 = (wf < _w0 + 0.03) & (EMM != 0); e2 = wf > _w1 - 0.05
taper[e1] = 0.5 - 0.5*np.cos(np.pi*(wf[e1]-_w0)/0.03); taper[e2] = 0.5 + 0.5*np.cos(np.pi*(wf[e2]-(_w1 - 0.05))/0.05)
import echo_common as _ecw; lnMMp = np.log(_ecw.wall_mass(Mf, ZSRC)*Msun/M_Pl); dt_echo = 4*(1 + 1/np.sqrt(1-chif**2))*lnMMp; rs_wall = -dt_echo/2        # detector-frame mass in the logarithm (echo_common.WALL_FRAME)
def echo_spec(phi0=0.0, rs_w=rs_wall, scale=1.0):
    W = R_B*np.exp(1j*phi0)*np.exp(-2j*kf*rs_w)*sq_fio; loop = R_in_f*W
    return T_f*W*a_in0*scale*taper/(1 - loop), loop
dwf = wf[1]-wf[0]
E_H0 = np.sum(alpha_H(wf)*np.abs(I_f)**2/(4*np.pi*wf**2*rp**2))*dwf/(2*np.pi)
w8b, F8 = spectrum(tp, F_rd(tp), 16); okb = (w8b > max(W_LO - 0.05, 1e-4)) & (w8b < W_HI + 0.05)
E_RD = np.sum(np.abs(F8[okb])**2/w8b[okb]**2)*abs(w8b[1]-w8b[0])/(2*np.pi)/(4*np.pi)
dEH_w = alpha_H(wf)*np.abs(I_f)**2/(4*np.pi*wf**2*rp**2)       # horizon energy spectrum of the ingoing packet (arbitrary units)
E_H0g = np.sum(np.abs(dEH_w))*dwf/(2*np.pi)                     # gross absorbed energy: superradiant (k < 0) part counted by its magnitude
NET_OVER_GROSS = float(E_H0/E_H0g)                              # net absorbed energy / gross absorbed energy of the packet
scaleE = np.sqrt(E_RD/E_H0g)                                   # normalisation eps_E = 1: GROSS absorbed energy int |dE_H/dw| dw = E_RD (net = NET_OVER_GROSS*E_RD)
J_over_E = float(np.sum(m/wf*dEH_w)/np.sum(dEH_w))             # spectral angular-momentum flux: dJ/dE = int (m/w) dE_H / int dE_H
A_over_E = float(np.sum(kf/wf*dEH_w)/np.sum(dEH_w))            # first law: (kappa/8pi) dA = dE - Omega_H dJ = int (k/w) dE_H
print(f'[4] spectral J/E = {J_over_E:.4f} (m/wbar with |I|^2-weighted mean: {m/(np.sum(wf*np.abs(I_f)**2)/np.sum(np.abs(I_f)**2)):.4f}); superradiant share of dE_H = {np.sum(dEH_w[kf < 0])/np.sum(dEH_w):+.4f}; (dE - Om dJ)/dE = {A_over_E:.4f}; net/gross absorbed energy = {NET_OVER_GROSS:.4f}')
Y22 = np.sqrt(5/(4*np.pi)); hd_phys = np.gradient(h_/Y22, t_); winp = np.clip((tau_ - tau0)/wlen, 0, 1); winp = np.where(winp <= 0, 0, np.where(winp >= 1, 1, 0.5 - 0.5*np.cos(np.pi*winp)))*endtaper(tau_)
E_RD_phys_Msun = (c_SI**3/G_SI)*(dist*3.0856775814913674e22)**2/(16*np.pi)*2/c_SI**2/Msun*np.trapezoid(np.abs(hd_phys*winp)**2, t_)
if POST is None and not ARGS.absorbing_hole:      # default: (M_f, chi_f) is the hole AFTER absorption; progenitor (M_i, chi_i) and packet normalisation on the absorbing hole
    import echo_common as _ec
    _I2 = np.abs(I_f)**2; _Efr = E_RD_phys_Msun/Mf; scaleE_remnant = float(scaleE)
    if ARGS.progenitor_of is not None:
        POST = dict(json.load(open(f'{ARGS.progenitor_of}/params_for_backreaction.json'))['pre_absorption_mapping']); _pm = _ec.progenitor_from_block(wf, _I2, chif, POST, m, ELL)
        POST.update(run=ARGS.progenitor_of, amp_factor=_pm['amp_factor'], mode_net_over_gross_pre=_pm['net_frac'], net_over_gross_on_remnant=_pm['net_frac_on_remnant'], progenitor_from=ARGS.progenitor_of)
    else:
        _pg = _ec.progenitor(wf, _I2, chif, _Efr, m, ELL, chi_max=ARGS.chi_max); POST = _ec.settled_block(_pg, Mf, chif, _Efr, ZSRC)
    POST['scaleE_on_remnant'] = scaleE_remnant; scaleE = scaleE*POST['amp_factor']
    print(f"[4] settled remnant: progenitor chi_i = {POST['chi_pre']:.5f}, M_i/M_f = {1/POST['ratio']:.5f}, net/gross on it = {POST['net_over_gross_pre']:+.4f}, eps_E = {POST['eps_E_cap']:.4f}, k_c = {POST['kc_pre_units']*POST['ratio']:.5f}/M_f, packet amplitude x {POST['amp_factor']:.4f} (roots: {POST['n_roots']})")
S_E, loop = echo_spec(scale=scaleE)
u = np.arange(0.0, 12000.0, 0.5)
def to_time(Sw, u, strain=True):
    kern = (-2.0/wf**2) if strain else 1.0; out = np.zeros(len(u), complex)
    for i0 in range(0, len(u), 2000):
        uu = u[i0:i0+2000]; out[i0:i0+2000] = (np.exp(-1j*np.outer(uu, wf)) @ (Sw*kern))*dwf/(2*np.pi)
    return out
h_echo = to_time(S_E, u); h_prim = np.interp(u, tau_, hn.real) + 1j*np.interp(u, tau_, hn.imag)
print(f"[4] Delta t_echo={dt_echo:.1f} M={dt_echo*Mf_s:.3f}s  max loop gain={np.abs(loop).max():.4f}  E_H/E_RD(equal-Phi): net {E_H0/E_RD:.3e}, gross {E_H0g/E_RD:.3e}  first echo peak={np.abs(h_echo).max():.3e} (eps_E=1, gross)")
# joined template in physical units
t_imr = t_ - t_[ip]; t_full = np.arange(t_imr[0], 4.0, dt_s); h_full = np.zeros(len(t_full), complex); h_full[:len(t_imr)] = h_
u_phys = t_full/Mf_s; mask = (u_phys >= u[0]) & (u_phys <= u[-1]); h_ech = np.zeros(len(t_full), complex)
h_ech[mask] = (np.interp(u_phys[mask], u, h_echo.real) + 1j*np.interp(u_phys[mask], u, h_echo.imag))*sc
h_tot = h_full + h_ech
with open(f'{OUT}/imr_plus_boltzmann_echoes.csv', 'w', newline='') as f:
    wcsv = csv.writer(f); wcsv.writerow(['t_rel_peak_s', 'h_plus_total', 'h_cross_total', 'h_plus_echo', 'h_cross_echo'])
    for i in np.nonzero(t_full >= -0.5)[0]: wcsv.writerow([f"{t_full[i]:.7f}", f"{h_tot[i].real:.6e}", f"{-h_tot[i].imag:.6e}", f"{h_ech[i].real:.6e}", f"{-h_ech[i].imag:.6e}"])
np.savez_compressed(f'{OUT}/echo_spectra.npz', omega=wf, k=kf, Gamma=Gam_f, R_in_SN=R_in_f, T_SN_to_psi4inf=T_f, A_trans=Atr_f, sqrt_fin_over_fout=sq_fio, R_wall=R_B,
                    incident_psi4_spectrum_rstar_m20=I_f, echo_psi4_spectrum_equalE=S_E, u=u, h_echo_equalE=h_echo, h_primary=h_prim)
json.dump(dict(approximant=APPROX, J_over_E_spectral=J_over_E, A_over_E=A_over_E, M_f_Msun=Mf, chi_f=chif, r_plus=rp, Omega_H=OmH, T_H_over_Minv=T_H, rstar_wall_M=rs_wall, rstar_ref_M=RS_P, ell=ELL, emm=EMM, mode_file=ARGS.mode_file, tau_pk_M=tau_pk, tau0_M=tau0, wlen_M=wlen, tau_end_M=tau_end,
               scaleE=float(scaleE), E_H0_over_E_RD=float(E_H0/E_RD), E_H0gross_over_E_RD=float(E_H0g/E_RD), E_net_over_gross=NET_OVER_GROSS, normalisation='gross', **({'pre_absorption_mapping': POST} if POST else {})), open(f'{OUT}/params_for_backreaction.json', 'w'))

# ----------------------------------------------------------------------------------------------
# 5. Detectability (face-on source; masses rescale the dimensionless waveform)
#    Ground: single interferometer with F+ = 1, F_x = 0 -> rho^2 = 4 int |h+~|^2/S_n df,  |h+~|^2 = |H|^2/4 (H = FT of h+ - i hx).
#    LISA (RCL 2019, sky/polarization-averaged S_n, Eqs. 4,17): rho^2 = 4 int (|h+~|^2+|hx~|^2)/S_n df,  |h+~|^2+|hx~|^2 = |H|^2/2.
# ----------------------------------------------------------------------------------------------
du_M = dt_s/Mf_s; n_imr = int(2**np.ceil(np.log2(len(hn)*4)))
w_imr = -2*np.pi*np.fft.fftfreq(n_imr, d=du_M); H_imr = np.fft.fft(hn, n_imr)*du_M; oi = np.argsort(w_imr); w_imr = w_imr[oi]; H_imr = H_imr[oi]
def echo_H(M_msun, eps_E=1.0, phi0=0.0):
    dte = 4*(1 + 1/np.sqrt(1-chif**2))*np.log(M_msun*Msun/M_Pl); S, _ = echo_spec(phi0=phi0, rs_w=-dte/2, scale=np.sqrt(eps_E*E_RD/E_H0g)); return -2*S/wf**2, dte
def lisa_psd(f):   # Robson, Cornish & Liu 2019, sky-averaged, 4-yr galactic confusion
    L = 2.5e9; fstar = 19.09e-3; P_oms = (1.5e-11)**2*(1+(2e-3/f)**4); P_acc = (3e-15)**2*(1+(0.4e-3/f)**2)*(1+(f/8e-3)**4)
    A, al, be, ka, ga, fk = 9e-45, 0.138, -221, 521, 1680, 0.00113
    f = np.asarray(f, dtype=float); lo = f < 0.1; Sc = np.zeros_like(f); fc = f[lo]
    Sc[lo] = A*fc**(-7/3)*np.exp(-fc**al + be*fc*np.sin(ka*fc))*(1 + np.tanh(ga*(fk - fc)))   # confusion term: evaluated only where it is non-negligible (overflows above ~3 Hz)
    return 10/(3*L**2)*(P_oms + 2*(1+np.cos(f/fstar)**2)*P_acc/(2*np.pi*f)**4)*(1 + 0.6*(f/fstar)**2) + Sc
def ground_psd(name, flow, fhigh=8192.0, df=0.05):
    n = int(fhigh/df)+1; p = getattr(ppsd, name)(n, df, flow); f = p.sample_frequencies.numpy(); S = p.numpy(); ok = (S > 0) & (f >= flow); return f[ok], S[ok]
PSDS = {'aLIGO (design)': ground_psd('aLIGOZeroDetHighPower', 10.0), 'Einstein Telescope (ET-D)': ground_psd('EinsteinTelescopeP1600143', 3.0),
        'Cosmic Explorer': ground_psd('CosmicExplorerP1600143', 5.0)}
fl_ = np.logspace(-5, 0, 4000); PSDS['LISA (4 yr)'] = (fl_, lisa_psd(fl_))
POL_POWER = {'aLIGO (design)': 0.25, 'Einstein Telescope (ET-D)': 0.25, 'Cosmic Explorer': 0.25, 'LISA (4 yr)': 0.5}
def snr_of(Hw, wg_, M_msun, D_Mpc, f_psd, S_psd, pol_power):
    Ms = M_msun*MSUN_S; Aamp = sc*(M_msun/Mf)*(dist/D_Mpc); f = wg_/(2*np.pi*Ms); ok = (f > f_psd[0]) & (f < f_psd[-1]) & (wg_ > 0)   # sc: peak strain of the source at its own distance `dist`
    Sn = np.interp(f[ok], f_psd, S_psd); hf = Aamp*Ms*np.abs(Hw[ok]); return np.sqrt(4*pol_power*np.trapezoid(hf**2/Sn, f[ok]))
# regression check of the ground convention against pycbc.filter.sigma(h+) for the source as injected (62 Msun, 410 Mpc, ZDHP)
from pycbc.filter import sigma as _sigma
_fz, _Sz = PSDS['aLIGO (design)']; _hp = hp.copy(); _hp.resize(int(2**np.ceil(np.log2(len(_hp)))))
_psd = ppsd.aLIGOZeroDetHighPower(len(_hp)//2 + 1, _hp.delta_f, 10.0)
_s_pycbc = float(_sigma(_hp, psd=_psd, low_frequency_cutoff=20.0))
_ff = np.fft.rfftfreq(len(_hp), d=_hp.delta_t); _Hp = np.fft.rfft(_hp.numpy())*_hp.delta_t; _ok = (_ff >= 20.0) & (_ff < 4096)
_s_ours = np.sqrt(4*np.trapezoid(np.abs(_Hp[_ok])**2/np.interp(_ff[_ok], _fz, _Sz), _ff[_ok]))
_s_cplx = snr_of(H_imr, w_imr, Mf, 410.0, np.r_[20.0, _fz[_fz > 20.0]], np.r_[np.interp(20.0, _fz, _Sz), _Sz[_fz > 20.0]], 0.25)
print(f"[5] SNR convention check (ZDHP, 20 Hz): pycbc sigma(h+)={_s_pycbc:.2f}  direct 4int|h+|^2/S={_s_ours:.2f}  snr_of(|H|^2/4)={_s_cplx:.2f}")
rows = []
for nm, (fp_, Sp_) in PSDS.items():
    ms = np.array([1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8]) if 'LISA' in nm else np.array([10, 20, 30, 45, 67, 90, 130, 200, 300, 500, 800, 1200, 2000])
    Dd = 3000.0 if 'LISA' in nm else 410.0
    for Mm in ms:
        He, dte = echo_H(Mm); si = snr_of(H_imr, w_imr, Mm, Dd, fp_, Sp_, POL_POWER[nm]); se = snr_of(He, wf, Mm, Dd, fp_, Sp_, POL_POWER[nm])
        rows.append(dict(detector=nm, M_msun=Mm, D_Mpc=Dd, snr_imr=si, snr_echo=se, ratio=se/si, D_echo8_Mpc=Dd*se/8, dt_echo_s=dte*Mm*MSUN_S))
with open(f'{OUT}/echo_detectability.csv', 'w', newline='') as f:
    wd = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wd.writeheader(); [wd.writerow(rw) for rw in rows]
print("[5] echo SNR at 410 Mpc for M_f=67 Msun:", {rw['detector']: round(rw['snr_echo'], 2) for rw in rows if rw['M_msun'] == 67})

# ----------------------------------------------------------------------------------------------
# 6. Figures
# ----------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); fig.subplots_adjust(wspace=0.35)
fr = runA['frames']; selr = (rs >= -120) & (rs <= 160)
ax[0].imshow(np.log10(fr[:, selr]+1e-12), origin='lower', aspect='auto', extent=[rs[selr][0], rs[selr][-1], runA['tfr'][0], runA['tfr'][-1]], vmin=-9, vmax=-1)
ax[0].axvline(rs_ph, color='w', ls='--', lw=1); ax[0].set_xlabel('$r_*$ [M]'); ax[0].set_ylabel('t [M]'); ax[0].set_title('ingoing packet, log10|Phi|')
ax[1].plot(wf, Gam_f, label='Gamma'); ax[1].plot(wf, np.abs(R_in_f)**2*sq_fio**2, label='|R_BH|^2'); ax[1].plot(wf, R_B**2, label='|R_wall|^2'); ax[1].plot(wf, np.abs(loop)**2, 'k--', label='loop'); ax[1].legend(); ax[1].set_xlabel('M omega')
ax[2].plot(u*Mf_s, h_echo.real*sc, lw=0.6); ax[2].set_xlabel('t after peak [s]'); ax[2].set_ylabel('h+ echo (strain)'); ax[2].set_xlim(0, 3)
fig.savefig(f'{OUT}/summary.png', dpi=150, bbox_inches='tight')
fig, ax = plt.subplots(figsize=(10, 3)); ax.plot(t_full, h_tot.real, lw=0.5, label='h+'); ax.plot(t_full, -h_tot.imag, lw=0.5, label='hx'); ax.plot(t_full, 20*h_ech.real, lw=0.4, color='0.5', label='echo h+ x20')
ax.set_xlim(-0.25, 1.3); ax.legend(); ax.set_xlabel('t rel. peak [s]'); fig.savefig(f'{OUT}/imr_plus_echoes.png', dpi=150, bbox_inches='tight')
fig, ax = plt.subplots(figsize=(5, 3.5))
for nm in PSDS: ax.loglog([rw['M_msun'] for rw in rows if rw['detector'] == nm], [rw['snr_echo'] for rw in rows if rw['detector'] == nm], 'o-', ms=3, label=nm)
ax.axhline(8, color='0.5', ls=':'); ax.set_xlabel('M_f [Msun]'); ax.set_ylabel('echo SNR'); ax.legend(fontsize=7); fig.savefig(f'{OUT}/detectability.png', dpi=150, bbox_inches='tight')
json.dump(dict(source=[m1/(1 + ZSRC), m2/(1 + ZSRC), s1z, s2z, dist], redshift=ZSRC, f_lower=ARGS.f_lower, approximant=APPROX, Mf=Mf, chif=chif, w220=[w220.real, w220.imag], T_H=T_H, OmH=OmH, dt_echo_M=dt_echo, dt_echo_s=dt_echo*Mf_s, E_H_over_E_RD_equalPhi=E_H0/E_RD, E_Hgross_over_E_RD_equalPhi=E_H0g/E_RD, E_net_over_gross=NET_OVER_GROSS, E_RD_phys_Msun=float(E_RD_phys_Msun), tau0=tau0, wlen=wlen, tau_end=float(tau_end), t_shift=t_shift, r_ph=r_ph, rstar_ph=rs_ph, r_plus=rp, lambda_frozen=lamR, fit_w220=[float(fit.x[2]), float(fit.x[3])], scan=[(str(d), float(e), float(l), float(fr)) for d, e, l, fr in scan],
               first_echo_peak_eps1=float(np.abs(h_echo).max()), max_loop=float(np.abs(loop).max()), **(({'settled_is_remnant': True, 'progenitor': dict(M_i_msun=POST['M_pre_msun'], chi_i=POST['chi_pre'], M_f_over_M_i=POST['ratio'], eps_E=POST['eps_E_cap'])} if POST.get('settled_is_remnant') else {'post_absorption_of': POST['run'], 'M_pre_msun': POST['M_pre_msun'], 'chi_pre': POST['chi_pre'], 'ratio': POST['ratio']}) if POST else {'absorbing_hole': True})), open(f'{OUT}/params.json', 'w'), indent=1)
# ----------------------------------------------------------------------------------------------
# 7. Frequency-dependent backreaction (Guo-Mathur objection) and detectability of the surviving signal
# ----------------------------------------------------------------------------------------------
import subprocess
if ARGS.skip_stages: print('[7-8] skipped (--skip-stages)')
elif os.path.exists('backreaction_detectability.py'):
    subprocess.run([sys.executable, 'backreaction_detectability.py', '--npz', f'{OUT}/echo_spectra.npz', '--params', f'{OUT}/params_for_backreaction.json', '--out', f'{OUT}/backreaction', '--tau0', str(tau0), '--wlen', str(wlen)], check=True)
else:
    print('[7] backreaction_detectability.py not found next to this script; skipping stage 7')
print("done; outputs in ./out")
