"""echo_common.py -- shared pieces of the backreaction model (used by backreaction_detectability.py,
backreaction_dip_figures.py, robustness_checks.py and the other scripts).  Units: G = c = 1, lengths in units of the remnant mass M = 1.

Bookkeeping of the paper: the IMR remnant (M_f, chi_f) is the hole AFTER the ingoing packet has been absorbed
(M_f = M_ADM - E_rad already contains the packet; the ringdown frequencies are those of the barrier that encloses it).  The hole that absorbs
the packet is the progenitor (M_i, chi_i) with M_i + dM = M_f, J_i + dJ = J_f, solved self-consistently by progenitor(): the packet field is the
horizon-side spectrum of the run on (M_f, chi_f), its energy and angular-momentum fluxes are evaluated with the Teukolsky-Press weights of the
absorbing hole (M_i, a_i), and the GROSS flux onto that hole is eps_E E_RD.  eps_E = 1 unless no progenitor with chi_i <= chi_max (0.998) exists;
then eps_E is the largest value that allows one (sub-extremality cap).

Backreaction mapping prescription (a model assumption, not a trapped-surface computation):
  * the ingoing packet adds dM = net absorbed energy and dJ = int (m/omega) dE_H to the progenitor;
  * the horizon area of the settled hole (M_f, chi_f) is mapped onto the (t, r) = const Boyer-Lindquist sphere of the PROGENITOR geometry with
    the same area, A_BL(r_eq) = A_f  (A_BL exact, not 4 pi (r^2 + a^2));
  * L_* = r_*(r_eq) - r_*^wall (progenitor geometry, Planck wall of the progenitor),  k_c = pi / L_* .
Runs carry this as the block 'pre_absorption_mapping' of params_for_backreaction.json (settled_block()); backreaction_net() reads it.
A run WITHOUT the block is an evaluation on the absorbing hole itself (kerr_echo_pipeline.py --absorbing-hole): forward mapping from its own hole.
"""
import os, json
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.interpolate import CubicSpline as _CS
Msun = 1.98847e30; G_SI, c_SI, hbar = 6.6743e-11, 2.99792458e8, 1.054571817e-34; M_Pl = np.sqrt(hbar*c_SI/G_SI)

def kerr(a, M=1.0):
    rp = M + np.sqrt(M**2 - a**2); rm = M - np.sqrt(M**2 - a**2); return rp, rm
def rstar_of_r(rv, a, M=1.0):
    rp, rm = kerr(a, M); return rv + 2*M*rp/(rp - rm)*np.log((rv - rp)/(2*M)) - 2*M*rm/(rp - rm)*np.log((rv - rm)/(2*M))
WALL_FRAME = os.environ.get('ECHO_WALL_FRAME', 'detector')          # mass in the Planck-surface logarithm: 'detector' (paper: the detector-frame mass, as everywhere else) or 'source' (earlier convention, kept for comparison)
assert WALL_FRAME in ('detector', 'source')
def wall_mass(M_det_msun, z=0.0):
    """mass [Msun] in the logarithm of the Planck-distance surface for a remnant of detector-frame mass M_det_msun at redshift z"""
    return M_det_msun if WALL_FRAME == 'detector' else M_det_msun/(1 + z)
def wall_mass_from_source(M_src_msun, z=0.0):
    """the same from the source-frame mass: (1+z) M_src (paper) or M_src (earlier convention); arrays broadcast"""
    return (1 + np.asarray(z))*M_src_msun if WALL_FRAME == 'detector' else M_src_msun
def wall_rstar(M_msun, chi, M_for_wall_msun=None):
    """Planck-distance wall of Abedi et al. (2017): r*_wall = -(Delta t_echo)/2, Delta t = 4(1+1/sqrt(1-chi^2)) ln(M/M_Pl) [units M].
    M_for_wall_msun: mass to use in the logarithm (default: M_msun, the detector-frame mass; see wall_mass)."""
    Mw = M_msun if M_for_wall_msun is None else M_for_wall_msun
    return -0.5*4*(1 + 1/np.sqrt(1 - chi**2))*np.log(Mw*Msun/M_Pl)
def backreaction_net(prm, M_msun, chi, E_frac, J_over_E, eps_E=1.0, **kw):
    """Equal-area mapping of a run.  Runs without the block 'pre_absorption_mapping' (evaluation on the hole BEFORE absorption, --absorbing-hole): forward
    backreaction() from (M_msun, chi) with the net/gross ratio of the run.  Runs with the block (default: settled remnant, settled_is_remnant = True; also the
    legacy --post-absorption-of runs): the absorption is that of the progenitor stored in the block (chi_pre, M_pre = M_msun/ratio, its increments and Planck
    wall, eps_E scaled by eps_E_cap); the result (L_*, k_c, mOmH of the progenitor, rs_new, rs_wall_pre) is converted to units of the run mass M_msun, dM, dJ,
    dr_eq, dA_rel stay in units of the progenitor mass, and rs_wall is the Planck wall of the hole of the run (the remnant)."""
    pre = prm.get('pre_absorption_mapping')
    if pre is None: return backreaction(M_msun, chi, E_frac, J_over_E, eps_E, net_frac=prm.get('E_net_over_gross', 1.0), **kw)
    ratio = pre['ratio']; Mw = kw.pop('M_wall_msun', None); Mw_pre = None if Mw is None else Mw/ratio
    eps_E = eps_E*pre.get('eps_E_cap', 1.0)              # sub-extremality cap of the packet energy (settled-remnant runs; 1 otherwise)
    br = backreaction(M_msun/ratio, pre['chi_pre'], E_frac*ratio, pre['J_over_E_pre'], eps_E, net_frac=pre['net_frac_pre'], M_wall_msun=Mw_pre, **kw)
    rp_post = 1 + np.sqrt(1 - chi*chi)
    return dict(dM=br['dM'], dJ=br['dJ'], chi_new=br['chi_new'], dA_rel=br['dA_rel'], r_eq=br['r_eq'], dr_eq=br['dr_eq'], rs_new=br['rs_new']/ratio,
                rs_wall=wall_rstar(M_msun, chi, Mw), Lstar=br['Lstar']/ratio, kc=br['kc']*ratio, mOmH=br['mOmH']*ratio, mOmH_new=2*chi/(2*rp_post),
                Lstar_pre_units=br['Lstar'], kc_pre_units=br['kc'], rs_wall_pre=br['rs_wall']/ratio)
def area_BL_sphere(r, a, M=1.0):
    """Exact area of the t = const, r = const Boyer-Lindquist 2-surface: 2 pi int sin(th) sqrt((r^2+a^2)^2 - Delta a^2 sin^2 th) dth."""
    D = r**2 - 2*M*r + a**2
    return 2*np.pi*quad(lambda th: np.sin(th)*np.sqrt((r**2 + a**2)**2 - D*a**2*np.sin(th)**2), 0, np.pi, epsabs=0, epsrel=1e-13)[0]
def backreaction(M_msun, chi, E_frac, J_over_E, eps_E=1.0, exact_area=True, M_wall_msun=None, M_before=1.0, net_frac=1.0):
    """Trapped-layer estimate. E_frac = E_RD / M (M = hole mass before absorption, = 1 in code units); J_over_E = (dJ/dE_net) of the packet.
    eps_E E_RD is the GROSS absorbed energy (int |dE_H/dw| dw); net_frac = net/gross absorbed energy of the packet, so dM = net_frac eps_E E_RD."""
    a = chi*M_before; M = M_before; rp, rm = kerr(a, M)
    dM = eps_E*E_frac*net_frac*M; dJ = J_over_E*dM
    Mn = M + dM; an = (a*M + dJ)/Mn; rpn = Mn + np.sqrt(Mn**2 - an**2); A_new = 4*np.pi*(rpn**2 + an**2)
    if exact_area:
        r_eq = brentq(lambda r: area_BL_sphere(r, a, M) - A_new, rp*(1 + 1e-15), rp + 1.0, xtol=1e-16, rtol=1e-15)
    else:
        r_eq = np.sqrt(rpn**2 + an**2 - a**2)
    rs_w = wall_rstar(M_msun, chi, M_wall_msun); Lstar = rstar_of_r(r_eq, a, M) - rs_w
    OmH = a/(2*M*rp); OmHn = an/(2*Mn*rpn)
    return dict(dM=dM, dJ=dJ, chi_new=an/Mn, dA_rel=A_new/(4*np.pi*(rp**2 + a**2)) - 1, r_eq=r_eq, dr_eq=r_eq - rp, rs_new=rstar_of_r(r_eq, a, M),
                rs_wall=rs_w, Lstar=Lstar, kc=np.pi/Lstar, mOmH=2*OmH, mOmH_new=2*OmHn)

# ---------------------------------------------------------------- escape windows (response functions S(k); |S| <= 1)
def window(k, kc, kind='raised-cosine', lo=0.7, hi=1.3, order=4):
    """kind: 'raised-cosine' (default of the paper: flat to lo*kc, cosine roll-off to hi*kc, zero phase);
       'top-hat' (|k| < kc); 'gaussian' (exp(-k^2/2 s^2) with the same integral as the raised cosine, s = kc/sqrt(2 pi)*2);
       'butterworth' (|S|^2 = 1/(1+(k/kc)^(2 order)), zero phase);
       'causal-butterworth' (same |S|, minimum-phase analog Butterworth in k: poles in the lower half k-plane, causal in u)."""
    k = np.asarray(k, float); x = np.abs(k)/kc
    if kind == 'raised-cosine':
        return np.where(x < lo, 1.0, np.where(x > hi, 0.0, 0.5 + 0.5*np.cos(np.pi*(x - lo)/(hi - lo)))).astype(complex)
    if kind == 'top-hat':
        return (x < 1.0).astype(complex)
    if kind == 'gaussian':
        s = kc*np.sqrt(2.0/np.pi)              # int exp(-k^2/2s^2) dk = sqrt(2 pi) s = 2 kc = int S_raised-cosine dk
        return np.exp(-k**2/(2*s**2)).astype(complex)
    if kind == 'butterworth':
        return (1/np.sqrt(1 + x**(2*order))).astype(complex)
    if kind == 'causal-butterworth':
        # H(k) = prod_j (-p_j)/(k - p_j), p_j = kc exp(-i theta_j), theta_j = pi (2j+1)/(2 order) in (0, pi): Im p_j < 0.
        # With h(u) = (1/2pi) int H e^{-iku} dk, poles in the lower half plane give h(u) = 0 for u < 0 (causal).
        H = np.ones_like(k, dtype=complex)
        for j in range(order):
            p = kc*np.exp(-1j*np.pi*(2*j + 1)/(2*order)); H *= (-p)/(k - p)
        return H
    raise ValueError(kind)

# ---------------------------------------------------------------- detectors (identical definitions to backreaction_detectability.py)
def lisa_psd(f):
    L = 2.5e9; fstar = 19.09e-3; P_oms = (1.5e-11)**2*(1 + (2e-3/f)**4); P_acc = (3e-15)**2*(1 + (0.4e-3/f)**2)*(1 + (f/8e-3)**4)
    A_, al, be, ka, ga, fk = 9e-45, 0.138, -221, 521, 1680, 0.00113
    f = np.asarray(f, dtype=float); instr = 10/(3*L**2)*(P_oms + 2*(1 + np.cos(f/fstar)**2)*P_acc/(2*np.pi*f)**4)*(1 + 0.6*(f/fstar)**2)
    # galactic confusion (Robson+19, 4 yr): the exponential overflows for f > ~3 Hz where the tanh factor is already 0 -> evaluate only below 0.1 Hz (factor < 1e-100 there)
    lo = f < 0.1; conf = np.zeros_like(f); fc = f[lo]
    conf[lo] = A_*fc**(-7/3)*np.exp(-fc**al + be*fc*np.sin(ka*fc))*(1 + np.tanh(ga*(fk - fc)))
    return instr + conf
def taiji_psd(f):
    """Taiji, sky- and polarisation-averaged: Eq. (7) of Liu, Ruan & Guo, PRD 107, 064021 (2023) -- the Robson-Cornish-Liu form with arm length 3e9 m,
    position noise 8 pm/rtHz and acceleration noise 3 fm/s^2/rtHz -- plus their 4-yr Galactic confusion fit [Eq. (6), Table I; valid for 0.1-10 mHz, zero outside]"""
    L = 3e9; fstar = c_SI/(2*np.pi*L); f = np.asarray(f, dtype=float); P_dp = (8e-12)**2*(1 + (2e-3/f)**4); P_acc = (3e-15)**2*(1 + (0.4e-3/f)**2)*(1 + (f/8e-3)**4)
    instr = 10/(3*L**2)*(P_dp + 2*(1 + np.cos(f/fstar)**2)*P_acc/(2*np.pi*f)**4)*(1 + 0.6*(f/fstar)**2)
    a = (-85.5448, -3.23671, -1.64187, -1.14711, 0.0325887, 0.187854); conf = np.zeros_like(f); b = (f > 1e-4) & (f < 1e-2); x = np.log(f[b]/1e-3)
    conf[b] = np.exp(sum(a_*x**i for i, a_ in enumerate(a)))
    return instr + conf
def tianqin_psd(f):
    L = np.sqrt(3)*1e8; fstar = c_SI/(2*np.pi*L); return 10/(3*L**2)*(1e-24 + 4e-30/(2*np.pi*f)**4*(1 + 1e-4/f))*(1 + (f/(0.41*fstar))**2)
def decigo_psd(f):
    fp = 7.36; return 2.5*(7.05e-48*(1 + (f/fp)**2) + 4.8e-51*f**(-4)/(1 + (f/fp)**2) + 5.33e-52*f**(-4))
def ground_psd(name, flow, here, fhigh=4096.0, df=0.05):
    import os, pycbc.psd as ppsd
    if name.endswith('.txt'):
        dd = np.loadtxt(os.path.join(here, name)); f = np.arange(flow, min(fhigh, dd[-1, 0]), df); return f, np.interp(f, dd[:, 0], dd[:, 1])**2
    n = int(fhigh/df) + 1; p = getattr(ppsd, name)(n, df, flow); f = p.sample_frequencies.numpy(); S = p.numpy(); ok = (S > 0) & (f >= flow); return f[ok], S[ok]
GROUND = {'aLIGO O4': ('aLIGO_O4_high_asd.txt', 10.3), 'aLIGO design': ('aLIGOZeroDetHighPower', 10.0), 'A+': ('aLIGOAPlusDesignSensitivityT1800042', 10.0),
          'Adv. Virgo': ('AdVDesignSensitivityP1200087', 10.0), 'KAGRA': ('KAGRADesignSensitivityT1600593', 10.0), 'ET-D': ('EinsteinTelescopeP1600143', 3.0), 'CE': ('CosmicExplorerP1600143', 5.0)}
# ---------------------------------------------------------------- LIGO Hanford-Livingston network
# Every LIGO entry of the paper ('aLIGO O4', 'aLIGO design', 'A+') is the two-detector Hanford-Livingston network: both interferometers at their actual
# positions and orientations (LAL response tensors), the same noise curve in both, SNRs added in quadrature.  For a face-on source the response of one
# detector is F+^2 + Fx^2 (independent of the polarisation angle); the 'optimal' network SNR is taken at the sky position that maximises
# W^2 = sum_d (F+^2 + Fx^2)_d  (W^2 = 1.887 instead of 2 for co-located, co-aligned detectors).  Network SNR = W x single-interferometer optimal SNR, which is
# implemented as an effective noise curve S_n/W^2 (network_psds / all_psds), so that every script that integrates |h|^2/S_n returns the network value.
LIGO = ('aLIGO O4', 'aLIGO design', 'A+')
DET_LABEL = {'aLIGO O4': 'LIGO H-L, O4', 'aLIGO design': 'LIGO H-L, design', 'A+': 'LIGO H-L, A+'}       # display names (figures); dictionary keys stay unchanged
_HL = {}
def _hl_response():
    import lal
    return [np.array(lal.CachedDetectors[k].response, float) for k in (lal.LHO_4K_DETECTOR, lal.LLO_4K_DETECTOR)]
def hl_patterns(theta, phi, psi=0.0):
    """F+, Fx of Hanford and Livingston for a source at Earth-fixed colatitude theta and longitude phi with polarisation angle psi: array [detector, (+, x), ...]"""
    theta, phi, psi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float), np.asarray(psi, float)); st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    x0 = np.array([sp, -cp, np.zeros_like(st)]); y0 = np.array([-ct*cp, -ct*sp, st])                 # unit vectors transverse to the line of sight (west, north on the sky)
    x = x0*np.cos(psi) + y0*np.sin(psi); y = -x0*np.sin(psi) + y0*np.cos(psi); out = []
    for D in _hl_response():
        Dx = np.einsum('ij,j...->i...', D, x); Dy = np.einsum('ij,j...->i...', D, y)
        out.append([np.sum(x*Dx, 0) - np.sum(y*Dy, 0), np.sum(x*Dy, 0) + np.sum(y*Dx, 0)])
    return np.array(out)
def hl_network(n=400000, seed=20261114):
    """dict: W2_opt = max over the sky of sum_d (F+^2 + Fx^2); its sky position; sky grid of the two single-detector responses g_d = F+^2 + Fx^2 (for unequal
    noise, hl_combine); 'samples' = sorted projection factors w <= 1 of the network SNR relative to the optimal network SNR for random sky position,
    polarisation and inclination (the two-detector analogue of the single-detector factor Theta/4 of Finn and Chernoff)."""
    if 'net' in _HL: return _HL['net']
    from scipy.optimize import minimize
    th, ph = np.meshgrid(np.linspace(0, np.pi, 361), np.linspace(0, 2*np.pi, 721), indexing='ij'); F = hl_patterns(th, ph); g = F[:, 0]**2 + F[:, 1]**2; G = g.sum(0); i = np.unravel_index(np.argmax(G), G.shape)
    f_ = lambda v: -np.sum(hl_patterns(v[0], v[1])**2); r = minimize(f_, [th[i], ph[i]], method='Nelder-Mead', options=dict(xatol=1e-10, fatol=1e-14)); W2 = float(-r.fun)
    rng = np.random.default_rng(seed); c = rng.uniform(-1, 1, n); t_ = np.arccos(rng.uniform(-1, 1, n)); p_ = rng.uniform(0, 2*np.pi, n); s_ = rng.uniform(0, np.pi, n); Fs = hl_patterns(t_, p_, s_)
    w = np.sqrt(np.sum(Fs[:, 0]**2*((1 + c**2)/2)**2 + Fs[:, 1]**2*c**2, 0)/W2)
    _HL['net'] = dict(W2_opt=W2, W_opt=float(np.sqrt(W2)), theta_opt=float(r.x[0]), phi_opt=float(r.x[1] % (2*np.pi)), g_opt=[float(v) for v in (hl_patterns(r.x[0], r.x[1])**2).sum(1)], gH=g[0].ravel(), gL=g[1].ravel(), samples=np.sort(w),
                      mean_w2=float(np.mean(w**2)), n=n, seed=seed)
    return _HL['net']
def hl_combine(rho_H, rho_L):
    """optimal network SNR of a face-on source for different single-interferometer optimal SNRs in Hanford and Livingston (e.g. measured noise): max over the sky of sqrt(g_H rho_H^2 + g_L rho_L^2)"""
    N_ = hl_network(); a = np.asarray(rho_H, float)**2; b = np.asarray(rho_L, float)**2
    return np.sqrt(np.max(N_['gH'][(None,)*a.ndim + (slice(None),)]*a[..., None] + N_['gL'][(None,)*b.ndim + (slice(None),)]*b[..., None], axis=-1))
def network_psds(P):
    """replace the LIGO entries of a {name: (f, S_n)} dictionary by the effective Hanford-Livingston network noise S_n/W^2 (in place; returns P)"""
    W2 = hl_network()['W2_opt']
    for nm in LIGO:
        if nm in P: P[nm] = (P[nm][0], P[nm][1]/W2)
    return P
def all_psds(here, network=True):
    """noise curves of all detectors.  network=True (default): the LIGO entries are the effective noise of the Hanford-Livingston network, S_n/W^2;
    network=False: single-interferometer curves (noise-curve validation only)."""
    P = {nm: ground_psd(*v, here=here) for nm, v in GROUND.items()}; fl = np.logspace(-5, 1, 6000); fd = np.logspace(-3, 3, 6000)
    P['LISA'] = (fl, lisa_psd(fl)); P['Taiji'] = (fl, taiji_psd(fl)); P['TianQin'] = (fl, tianqin_psd(fl)); P['DECIGO'] = (fd, decigo_psd(fd)); return network_psds(P) if network else P
SPACE = {'LISA', 'Taiji', 'TianQin', 'DECIGO'}
def source_peak_strain(P, D_ref=410.0):
    """Face-on peak strain |h_+ - i h_x| of the source of a run (its params.json) at D_ref [Mpc]: the absolute scale `sc` of snr().
    The waveform uses the detector-frame masses (1+z) m of the run."""
    from pycbc.waveform import get_td_waveform
    src = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); z = P.get('redshift', 0.0) or 0.0
    hp, hc = get_td_waveform(approximant=P.get('approximant', 'IMRPhenomT'), mass1=src[0]*(1 + z), mass2=src[1]*(1 + z), spin1z=src[2], spin2z=src[3], distance=D_ref,
                             inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=P.get('f_lower', 20.0))
    return float(np.abs(hp.numpy() - 1j*hc.numpy()).max())

def snr(Htilde, w, M_msun, D_Mpc, f_psd, S_psd, pol_power, sc, Mf_ref, D_ref=410.0, MSUN_S=4.925491025543576e-06):
    """Face-on SNR of a dimensionless strain spectrum Htilde(w) (FT of h/|h|_peak, w in units 1/M); pol_power 1/4 (ground, F+=1) or 1/2 (space)."""
    Ms = M_msun*MSUN_S; Aamp = sc*(M_msun/Mf_ref)*(D_ref/D_Mpc); f = w/(2*np.pi*Ms); ok = (f > f_psd[0]) & (f < f_psd[-1]) & (w > 0)
    if ok.sum() < 2: return 0.0
    Sn = np.interp(f[ok], f_psd, S_psd); hf = Aamp*Ms*np.abs(Htilde[ok]); tr = getattr(np, 'trapezoid', None) or np.trapezoid
    return float(np.sqrt(4*pol_power*tr(hf**2/Sn, f[ok])))

def edge_taper(w, w0=None, w1=None, lo=0.03, hi=0.05):
    """cosine tapers over the first `lo` and the last `hi` of the frequency band [w0, w1] of a run (default: the ends of the grid w).  The band of the pipeline follows the
    superradiant threshold with spin (0.25-0.75 for the GW150914-like run), so the edges must be taken from the stored grid and not assumed."""
    w = np.asarray(w, float); w0 = w[0] if w0 is None else w0; w1 = w[-1] if w1 is None else w1; t = np.ones_like(w); e1 = w < w0 + lo; e2 = w > w1 - hi
    t[e1] = 0.5 - 0.5*np.cos(np.pi*(w[e1] - w0)/lo); t[e2] = 0.5 + 0.5*np.cos(np.pi*(w[e2] - (w1 - hi))/hi); return np.clip(t, 0.0, 1.0)
# ---------------------------------------------------------------- re-formed surface (reformed_cavity.py): SNR gain relative to the single-reflection survivor
_RG_CACHE = {}
def reformed_gain(M_msun, wall, stat='median', N=100, path=None):
    """rho_reformed/rho_survivor for a surface that re-forms after the absorption (Boltzmann: N -> inf; perfect: after N = 100 or 1000 round trips).
    Detector-independent to <0.5% (narrow band); interpolated in log M from reformed_cavity.json; stat = 'min' | 'max' | 'median' over the surface phase phi0."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs', 'V0', 'reformed_cavity.json')
    if path not in _RG_CACHE: _RG_CACHE[path] = json.load(open(path))
    d = _RG_CACHE[path]; Mg = np.array(d['M_grid'])
    if wall == 'Boltzmann' and 'gain_boltzmann_stats' in d: g = np.array(d['gain_boltzmann_stats'][stat])     # statistics over the fine phase grid of reformed_cavity.py (--nphi-stat)
    else: G = np.array(d['gain_boltzmann'] if wall == 'Boltzmann' else d[f'gain_perfect_N{N}']); g = {'min': G.min(1), 'max': G.max(1), 'median': np.median(G, 1)}[stat]
    return np.interp(np.log(np.clip(np.asarray(M_msun, float), Mg[0], Mg[-1])), np.log(Mg), g)
def reformed_ratio_PB(M_msun, N=100, path=None):
    """(min, median, max) over phi0 of G_P(N)/G_B: perfect-to-Boltzmann ratio of the re-formed gains at the same surface phase"""
    reformed_gain(M_msun, 'Boltzmann', path=path); path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs', 'V0', 'reformed_cavity.json')
    d = _RG_CACHE[path]; R = np.array(d[f'gain_perfect_N{N}'])/np.array(d['gain_boltzmann']); Mg = np.array(d['M_grid']); x = np.log(np.clip(np.asarray(M_msun, float), Mg[0], Mg[-1]))
    return tuple(np.interp(x, np.log(Mg), g) for g in (R.min(1), np.median(R, 1), R.max(1)))

# ---------------------------------------------------------------- horizon flux weight (Teukolsky-Press), stand-alone copy of the pipeline's alpha_H
def spheroidal_lambda(w, a, m=2, ell=2, s=-2, lmax=13):
    """Teukolsky lambda = A + a^2 w^2 - 2 a m w for real w (spin-weighted spherical basis, cos(theta) recurrence)."""
    ls = np.arange(max(2, abs(m)), lmax + 1); C = np.diag(-s*m/(ls*(ls + 1.)))
    for j, l in enumerate(ls[:-1]):
        u = l + 1; C[j, j+1] = C[j+1, j] = np.sqrt((u*u - m*m)*(u*u - s*s))/(u*np.sqrt((2*l + 1)*(2*l + 3)))
    C1 = C[:-1, :-1]; C2 = (C@C)[:-1, :-1]; ls = ls[:-1]
    A = np.linalg.eigvalsh(np.diag(ls*(ls + 1) - s*(s + 1)) - (a*w)**2*C2 + 2*a*w*s*C1)[ell - max(2, abs(m))]
    return A + (a*w)**2 - 2*a*m*w
def alpha_H(w, a, m=2, ell=2):
    """dE_H/dw = alpha_H |Z_H|^2/(4 pi w^2 r_+^2): vanishes linearly at k = w - m Omega_H = 0 and is negative (superradiant) for k < 0."""
    w = np.atleast_1d(np.asarray(w, float)); rp = 1 + np.sqrt(1 - a*a); k = w - m*a/(2*rp); eps = np.sqrt(1 - a*a)/(4*rp)
    lam = np.array([spheroidal_lambda(x, a, m, ell) for x in w])
    C = ((lam + 2)**2 + 4*a*w*m - 4*a*a*w*w)*(lam*lam + 36*a*w*m - 36*a*a*w*w) + (2*lam + 3)*(96*a*a*w*w - 48*a*w*m) + 144*w*w*(1 - a*a)
    return 256*(2*rp)**5*k*(k*k + 4*eps*eps)*(k*k + 16*eps*eps)*w**3/C
def packet_band_fractions(run, kc, band_factor=1.3):
    """Share of the ingoing packet inside |k| < band_factor k_c: of |Phi_in|^2 (field power) and of the GROSS horizon energy |dE_H/dw| (per cent);
    plus, if td_run.npz exists, the gross horizon flux of the probe waveform over 0.05 < M w < 3 relative to the stored band (normalisation-band check)."""
    d = np.load(f'{run}/echo_spectra.npz'); p = json.load(open(f'{run}/params_for_backreaction.json')); a = p['chi_f']; w = d['omega']; k = d['k']
    I = d['incident_psi4_spectrum_rstar_m20']; de = alpha_H(w, a)*np.abs(I)**2/w**2; band = np.abs(k) < band_factor*kc
    out = dict(field_pct=100*np.sum(np.abs(I[band])**2)/np.sum(np.abs(I)**2), gross_pct=100*np.sum(np.abs(de[band]))/np.sum(np.abs(de)), band=[float(w[0]), float(w[-1])])
    if os.path.exists(f'{run}/td_run.npz'):
        td = np.load(f'{run}/td_run.npz'); tp = td['tp']; dt = tp[1] - tp[0]; n = len(tp)*16
        wf = -2*np.pi*np.fft.fftfreq(n, dt); F = np.fft.fft(td['Phi_p'], n)*dt; ok = (wf > 0.05) & (wf < 3.0); ww = wf[ok]; v = F[ok]
        dE = alpha_H(ww, a)*np.abs(v)**2/ww**2; inb = (ww >= w[0]) & (ww <= w[-1])
        out['gross_wide_over_band'] = float(np.sum(np.abs(dE))/np.sum(np.abs(dE[inb]))); out['wide_net_over_gross'] = float(np.sum(dE)/np.sum(np.abs(dE)))
        out['wide_J_over_E'] = float(np.sum(2/ww*dE)/np.sum(dE)); out['share_above_band_pct'] = 100*float(np.sum(np.abs(dE[ww > w[-1]]))/np.sum(np.abs(dE)))
    return out

def backreaction_final_is_remnant(M_msun, chi_f, E_frac, J_over_E, eps_E=1.0, net_frac=1.0, M_wall_msun=None):
    """Alternative bookkeeping: the IMR remnant (M_f, chi_f) is the hole AFTER absorption. The hole before is M_i = M_f - dM, J_i = J_f - dJ
    (same signed packet increments, in units of M_f), and the equal-area sphere (area of the final horizon) is built in the INITIAL Kerr geometry.
    Returns L_star in units of M_f and of M_i, k_c (per M_f) and the initial spin."""
    dM = eps_E*E_frac*net_frac; dJ = J_over_E*dM
    Mi = 1.0 - dM; Ji = chi_f - dJ; ai = Ji/Mi; rpi, rmi = kerr(ai, Mi)
    rpf = 1.0 + np.sqrt(1.0 - chi_f**2); A_f = 4*np.pi*(rpf**2 + chi_f**2)
    r_eq = brentq(lambda r: area_BL_sphere(r, ai, Mi) - A_f, rpi*(1 + 1e-15), rpi + 1.0, xtol=1e-16, rtol=1e-15)
    rs_w = wall_rstar(M_msun*Mi, ai/Mi, None if M_wall_msun is None else M_wall_msun*Mi)*Mi      # wall_rstar works in units of the hole mass it is given -> convert to M_f units
    Lstar = rstar_of_r(r_eq, ai, Mi) - rs_w
    return dict(chi_i=ai/Mi, M_i=Mi, Lstar_Mf=Lstar, Lstar_Mi=Lstar/Mi, kc=np.pi/Lstar, r_eq=r_eq)

# ---------------------------------------------------------------- progenitor of the settled remnant (hole BEFORE absorption)
_ANG = {}
def _ang_eig(m, ell, awmax):
    """Spline of the angular eigenvalue A(a w) = lambda - (a w)^2 + 2 m a w (spheroidal_lambda depends on a w only)."""
    c = _ANG.get((m, ell))
    if c is None or c[0] < awmax:
        hi = max(1.2*awmax, 1.0); x = np.linspace(0.0, hi, int(hi/0.002) + 2)
        c = (hi, _CS(x, np.array([spheroidal_lambda(v, 1.0, m, ell) - v*v + 2*m*v for v in x]))); _ANG[(m, ell)] = c
    return c[1]
def horizon_flux_weights(w, M, a, m=2, ell=2):
    """dE_H/dw per unit |Z_H|^2 = alpha_H/(4 pi w^2 r_+^2) (Teukolsky-Press) for a hole of mass M and spin parameter a = J/M; w in 1/(length unit of M).
    M = 1 reproduces alpha_H(w, a)/(4 pi w^2 r_+^2) of the pipeline."""
    w = np.asarray(w, float); rp = M + np.sqrt(M*M - a*a); k = w - m*a/(2*M*rp); eps = np.sqrt(M*M - a*a)/(4*M*rp); aw = a*w
    lam = _ang_eig(m, ell, float(np.max(aw)))(aw) + aw*aw - 2*m*aw
    C = ((lam + 2)**2 + 4*aw*m - 4*aw*aw)*(lam*lam + 36*aw*m - 36*aw*aw) + (2*lam + 3)*(96*aw*aw - 48*aw*m) + 144*w*w*(M*M - a*a)
    return 256*(2*M*rp)**5*k*(k*k + 4*eps*eps)*(k*k + 16*eps*eps)*w**3/C/(4*np.pi*w*w*rp*rp)
def packet_on_hole(w, I2, M, a, m=2, ell=2):
    """Flux split of the packet (|Z_H|^2 = I2 on the frequency grid w) on the hole (M, a): net/gross energy, J_net/E_gross, gross (arbitrary units)."""
    dE = horizon_flux_weights(w, M, a, m, ell)*I2; g = float(np.sum(np.abs(dE)))
    return dict(net=float(np.sum(dE))/g, jnet=float(np.sum(m/np.asarray(w, float)*dE))/g, gross=g, mOmH=m*a/(2*M*(M + np.sqrt(M*M - a*a))))
def progenitor(w, I2, chi_f, E_frac, m=2, ell=2, eps_E=1.0, chi_max=0.998, normalisation='gross'):
    """Hole BEFORE absorption, (M_i, chi_i) in units of M_f, such that absorbing the packet leaves the remnant (1, chi_f):
    M_i + dM = 1, chi_i M_i^2 + dJ = chi_f, with dM = eps E_frac net_i/gross_i, dJ = eps E_frac J_i/gross_i evaluated on (M_i, a_i)
    ('gross': gross flux onto the absorbing hole = eps E_RD; 'net': net flux = eps E_RD, needs net_i > 0).
    If no root with chi_i <= chi_max exists for eps_E, eps is lowered to the largest value that has one (sub-extremality cap; root at chi_max).
    Returns chi_i, M_i, ratio = M_f/M_i, net_frac, J_over_E [M_f], gross_i, gross_f, eps_E (after the cap), amp_factor (packet amplitude relative to
    a packet with gross flux = E_RD on the remnant itself), n_roots, mOmH_i [1/M_f]."""
    w = np.asarray(w, float); gr = normalisation == 'gross'
    def state(chii, eps):
        E = eps*E_frac; Mi = 1.0; p = None
        for _ in range(300):
            p = packet_on_hole(w, I2, Mi, chii*Mi, m, ell)
            if not gr and p['net'] <= 0: return None
            Mn = 1.0 - (E*p['net'] if gr else E)
            if abs(Mn - Mi) < 1e-14: break
            Mi = Mn
        return Mi, p, chii*Mi*Mi + (E*p['jnet'] if gr else E*p['jnet']/p['net']) - chi_f
    def f(chii, eps):
        st = state(chii, eps); return np.nan if st is None else st[2]
    def roots(eps):
        xs = np.linspace(max(chi_f - 0.45, 0.0), chi_max, 400); fs = np.array([f(x, eps) for x in xs]); out = []
        for i in range(len(xs) - 1):
            if np.isfinite(fs[i]) and np.isfinite(fs[i+1]) and fs[i]*fs[i+1] <= 0 and fs[i] != fs[i+1]: out.append(brentq(f, xs[i], xs[i+1], args=(eps,), xtol=1e-13))
        return out
    eps = eps_E; rts = roots(eps)
    if not rts:
        if not np.isfinite(f(chi_max, eps)): raise ValueError('no progenitor: net flux not positive on any admissible hole')
        eps = brentq(lambda e: f(chi_max, e), 1e-4*eps_E, eps_E, xtol=1e-10); rts = [chi_max]
    chii = min(rts, key=lambda x: abs(x - chi_f)); Mi, p, res = state(chii, eps); pf = packet_on_hole(w, I2, 1.0, chi_f, m, ell)
    amp = np.sqrt(eps*pf['gross']/p['gross']) if gr else np.sqrt(eps*pf['gross']/(p['gross']*p['net']))
    return dict(chi_i=float(chii), M_i=float(Mi), ratio=float(1/Mi), net_frac=float(p['net']), J_over_E=float(p['jnet']/p['net']), jnet=float(p['jnet']), gross_i=p['gross'], gross_f=pf['gross'],
                net_frac_on_remnant=pf['net'], eps_E=float(eps), amp_factor=float(amp), n_roots=len(rts), roots=[float(x) for x in rts], mOmH_i=float(p['mOmH']), residual=float(res),
                chi_max=chi_max, normalisation=normalisation)
def progenitor_from_block(w, I2, chi_f, blk, m=2, ell=2):
    """Packet of another mode (or run) on the progenitor stored in the block `blk` of a reference run: amplitude factor for gross flux onto that hole = eps E_RD."""
    Mi = 1/blk['ratio']; p = packet_on_hole(w, I2, Mi, blk['chi_pre']*Mi, m, ell); pf = packet_on_hole(w, I2, 1.0, chi_f, m, ell)
    return dict(amp_factor=float(np.sqrt(blk.get('eps_E_cap', 1.0)*pf['gross']/p['gross'])), net_frac=float(p['net']), net_frac_on_remnant=float(pf['net']))
def settled_block(prog, Mf_msun, chi_f, E_frac, z=0.0, run=None):
    """'pre_absorption_mapping' block of a settled-remnant run (keys as read by backreaction_net and fill_v5.py; quantities with _pre in units of M_i)."""
    r = prog['ratio']; gr = prog['normalisation'] == 'gross'
    br = backreaction(Mf_msun/r, prog['chi_i'], E_frac*r, prog['J_over_E']*r, prog['eps_E'], net_frac=prog['net_frac'] if gr else 1.0, M_wall_msun=wall_mass(Mf_msun, z)/r)
    assert abs(br['chi_new'] - chi_f) < 1e-8 and abs((1 + br['dM'])/r - 1) < 1e-9, ('progenitor does not settle on the remnant', br['chi_new'], chi_f, (1 + br['dM'])/r)
    return dict(run=run, settled_is_remnant=True, M_pre_msun=Mf_msun/r, chi_pre=prog['chi_i'], E_frac_pre=E_frac*r, J_over_E_pre=prog['J_over_E']*r, net_frac_pre=prog['net_frac'] if gr else 1.0,
                net_over_gross_pre=prog['net_frac'], M_wall_pre_msun=wall_mass(Mf_msun, z)/r, ratio=r, chi_post=chi_f, Lstar_pre_units=br['Lstar'], kc_pre_units=br['kc'], mOmH_pre_units=br['mOmH'],
                mOmH_post_pre_units=br['mOmH_new'], eps_E_cap=prog['eps_E'], amp_factor=prog['amp_factor'], n_roots=prog['n_roots'], chi_max=prog['chi_max'], normalisation=prog['normalisation'],
                dM_over_Mf=float(br['dM']/r), dJ_over_Mf2=float(br['dJ']/r**2), dA_rel=float(br['dA_rel']), net_over_gross_on_remnant=prog['net_frac_on_remnant'])
def barrier_list(obj):
    """barrier_grid.pkl is either a bare list of per-frequency dicts (old) or {'meta': ..., 'bar': [...]} (new, cache keyed by inputs)."""
    return obj['bar'] if isinstance(obj, dict) and 'bar' in obj else obj

def radial_cf(w, a, A_ang, depth=400, s=-2):
    """Leaver continued fraction of the s=-2, m=2 radial Teukolsky equation (Cook & Zalutskiy 2014 form, e^{-i w t}) for a given angular
    separation constant A (lambda_total = A + a^2 w^2 - 2 a m w). Zero <=> QNM. Used to quantify the frozen-eigenvalue approximation of the 1+1 evolution."""
    b = np.sqrt(1 - a*a); z = 1j*w; xi = -s - 1j*((1 + b)*w - a)/b; eta = -1j*((1 - b)*w - a)/b
    p = b*z; h = 1 + 2*s + xi + eta - 2*z; g = 1 + s + 2*eta; d = 1 + s + 2*xi
    v = A_ang + (a*w)**2 - 8*w*w + p*(2*h + g - d) + (1 + s - (g + d)/2)*(s + (g + d)/2)
    d1 = 4*p - 2*h + g - d - 2; d2 = 2*h - g + 2; d3 = h*(4*p - d) - v; d4 = h*(h - g + 1)
    j = np.arange(depth + 1); al = (j + 1)*(j + d); be = -2*j**2 + (d1 + 2)*j + d3; ga = j*j + (d2 - 3)*j + d4 - d2 + 2
    tail = be[-1]
    for n in range(depth - 1, -1, -1): tail = be[n] - al[n]*ga[n + 1]/tail
    return tail
def qnm_pole(a, w0, lam_of_w=None, lam_frozen=None, depth=400):
    """Fundamental l=m=2 pole: lam_of_w(complex w) -> exact Kerr QNM; lam_frozen (real constant A + a^2 w_R^2 - 2 a m w_R of the TD code) -> pole of the frozen equation."""
    from scipy.optimize import root
    def A_of(w):      # angular constant A = lambda_total - a^2 w^2 + 2 a m w; the TD code freezes lambda_total, so its effective A still varies with w
        return (lam_frozen if lam_frozen is not None else lam_of_w(w)) - (a*w)**2 + 4*a*w
    def eq(x):
        w = complex(*x); r = radial_cf(w, a, A_of(w), depth); return [r.real, r.imag]
    sol = root(eq, [w0.real, w0.imag], tol=1e-12); assert np.linalg.norm(sol.fun) < 1e-8, sol.fun
    return complex(*sol.x)
def spheroidal_lambda_complex(w, a, m=2, ell=2, s=-2, lmax=18):
    """Complex-frequency spheroidal eigenvalue (total lambda) by the same cos(theta) matrix method, eigenvalue continuously connected to l=ell."""
    ls = np.arange(max(2, abs(m)), lmax + 1); C_ = np.diag(-s*m/(ls*(ls + 1.)))
    for j, l in enumerate(ls[:-1]):
        u = l + 1; C_[j, j+1] = C_[j+1, j] = np.sqrt((u*u - m*m)*(u*u - s*s))/(u*np.sqrt((2*l + 1)*(2*l + 3)))
    C1 = C_[:-1, :-1]; C2 = (C_@C_)[:-1, :-1]; ls = ls[:-1]
    ev = np.linalg.eigvals(np.diag(ls*(ls + 1) - s*(s + 1)).astype(complex) - (a*w)**2*C2 + 2*a*w*s*C1)
    A = min(ev, key=lambda x: abs(x - (ell*(ell + 1) - s*(s + 1))))
    return A + (a*w)**2 - 2*a*m*w

def canonical_run_name(n): return {'P0': 'V0', 'PG': 'GW231123'}.get(n, n[2:] if n.startswith('P_') else n)   # post-absorption runs carry the name of their pre-absorption source
