"""LVK Default BBH population model of GWTC-4.0 / GWTC-5.0 (arXiv:2508.18083, arXiv:2605.27226 App. B.4):
Broken Power Law + 2 Peaks primary mass, power-law mass ratio with low-mass tapering of m2, truncated-Gaussian spin magnitudes, Gaussian + isotropic
spin tilts, power-law redshift evolution R(z) ~ (1+z)^kappa.  Hyperparameter names follow the LVK popsummary files:
  alpha_1, alpha_2, break_mass, mlow_1, delta_m_1, mmax, mpp_1, sigpp_1, mpp_2, sigpp_2, lam_0, lam_1 (primary mass); beta, mlow_2, delta_m_2 (mass ratio);
  mu_chi, sigma_chi (magnitudes); xi_spin, mu_spin, sigma_spin (tilts); lamb (kappa); rate (merger rate at z = 0, Gpc^-3 yr^-1)."""
import numpy as np
from scipy.special import erf
KEYS = ('alpha_1', 'alpha_2', 'break_mass', 'mlow_1', 'delta_m_1', 'mmax', 'mpp_1', 'sigpp_1', 'mpp_2', 'sigpp_2', 'lam_0', 'lam_1', 'beta', 'mlow_2', 'delta_m_2',
        'mu_chi', 'sigma_chi', 'xi_spin', 'mu_spin', 'sigma_spin', 'lamb', 'rate')
def planck_taper(m, mlow, dm):
    """S(m | mlow, dm) of Eq. (B13): 0 below mlow, 1 above mlow + dm"""
    m = np.asarray(m, float); x = m - mlow; out = np.where(x >= dm, 1.0, 0.0); mid = (x > 0) & (x < dm)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        f = np.exp(np.clip(dm/np.where(mid, x, 1.0) + dm/np.where(mid, x - dm, -1.0), -700, 700))
    return np.where(mid, 1.0/(1.0 + f), out)
def _lt_normal(m, mu, sig, low):
    """normal distribution truncated on the left at low (normalised on [low, inf))"""
    norm = 0.5*(1 - erf((low - mu)/(np.sqrt(2)*sig))); return np.where(m >= low, np.exp(-0.5*((m - mu)/sig)**2)/(np.sqrt(2*np.pi)*sig)/norm, 0.0)
def _trapw(x):
    w = np.zeros_like(x); d = np.diff(x); w[:-1] += d/2; w[1:] += d/2; return w
def p_m1(m1, h):
    """primary-mass density pi(m1) of Eq. (B12) on the grid m1, normalised on the grid; h: dict of scalars"""
    a1, a2, mb, lo, hi = h['alpha_1'], h['alpha_2'], h['break_mass'], h['mlow_1'], h['mmax']
    N = mb*((1 - (lo/mb)**(1 - a1))/(1 - a1) + ((hi/mb)**(1 - a2) - 1)/(1 - a2))
    bp = np.where((m1 >= lo) & (m1 < mb), (m1/mb)**(-a1), 0.0) + np.where((m1 >= mb) & (m1 < hi), (m1/mb)**(-a2), 0.0)
    p = (h['lam_0']*bp/N + h['lam_1']*_lt_normal(m1, h['mpp_1'], h['sigpp_1'], lo) + (1 - h['lam_0'] - h['lam_1'])*_lt_normal(m1, h['mpp_2'], h['sigpp_2'], lo))*planck_taper(m1, lo, h['delta_m_1'])
    return p/np.sum(p*_trapw(m1))
def p_q_given_m1(m1, q, h):
    """p(q | m1) ~ q^beta S(q m1 | mlow_2, delta_m_2) on the grid (len(m1), len(q)), normalised over q for every m1"""
    M2 = m1[:, None]*q[None, :]; p = q[None, :]**h['beta']*planck_taper(M2, h['mlow_2'], h['delta_m_2']); n = np.sum(p*_trapw(q)[None, :], axis=1)
    return np.where(n[:, None] > 0, p/np.where(n[:, None] > 0, n[:, None], 1.0), 0.0)
def p_m1q(m1, q, h): return p_m1(m1, h)[:, None]*p_q_given_m1(m1, q, h)
def rate_at(z, h): return h['rate']*(1 + z)**h['lamb']
def sample(hp, i): return {k: float(hp[k][i]) for k in KEYS}
def median(hp): return {k: float(np.median(hp[k])) for k in KEYS}
