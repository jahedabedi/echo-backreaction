"""absorption_trajectory.py -- hole trajectory during the absorption of the in-going packet, and slice-by-slice (arrival) quantities.

USE IN THE PAPER: only by arrival_reflection_check.py (Sec. III: timing of the absorption against the reflection, and the variant in which the Boltzmann
factor and the surface are those of the hole at the arrival of each slice).  The time-sliced ESCAPE filter below (filter, train) was examined and is NOT
used by the paper: the reflected wave climbs out in the settled hole, so the escape band is centred on the settled threshold (default evaluation).

Time-sliced model: adiabatic backreaction of the in-going packet on the horizon and on the Kerr background.

Model of the paper (Sec. III): the in-going post-merger packet is cut into time slices a(t_j) dt.  Each slice is reflected by the hole it finds at its
arrival: mass M(v), spin chi(v), threshold m Omega_H(v), temperature T_H(v), trapped layer L*(v) -> k_c(v) = pi/L*(v), and the Planck wall of that hole.
All reflected slices then cross the barrier of the settled hole (the post-absorption run).  The frequency omega is conserved at the reflection:

    R_1(w) = (1/a_p(w)) sum_j a(t_j) e^{i w t_j} dt  exp(-|w - mOm_j|/2T_j)  S(w - mOm_j; k_c,j)  exp(-2i (w - mOm') r*_wall,j)

Hole trajectory: time profiles of the k > 0 and k < 0 horizon fluxes of the packet of the PRE-absorption run (band-limited probe waveform, rebuilt from
the stored spectrum), each normalised to its frequency-domain total, so that the end state is exactly the equal-area mapping of the post-absorption run.
L*(v) = r*(r_eq(v)) - r*_wall(original hole), r_eq(v) = Boyer-Lindquist sphere of the ORIGINAL geometry with the horizon area of the hole at time v.
The packet of the post-absorption run (on which the reflection is built) is aligned to the trajectory by absorbed gross fraction.

Later bounces (re-formed surface): the same rule at every bounce.  The wave returning at bounce n brings (dM_n, dJ_n), forms its own trapped layer
(k_c,n from the equal-area rule on the settled hole) and is filtered by S(k'; k_c,n) around the settled threshold; these energies are too small to move the hole.

Everything is dimensionless except the logarithms of the Planck wall, so one object serves all masses:  A = Adiabatic(post_run);  A.filter(w, M_msun, M_wall_msun)
returns F(w) with   [static first reflection of the settled hole, without escape filter] x F  =  time-sliced first reflection.
"""
import os, json
import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
import echo_common as ec
HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE = {}

def _series(w, X, t, chunk=500):
    """x(t) = int X(w) e^{-iwt} dw/2pi on a uniform w grid"""
    dw = w[1] - w[0]; out = np.zeros(len(t), complex)
    for i in range(0, len(t), chunk): out[i:i+chunk] = (np.exp(-1j*np.outer(t[i:i+chunk], w)) @ X)*dw/(2*np.pi)
    return out
def _cum(y): c = np.concatenate([[0], np.cumsum(0.5*(y[1:] + y[:-1]))]); return c/c[-1]
def _resolve(path): return path if os.path.isabs(path) or os.path.exists(path) else os.path.join(HERE, path)

def absorption_profile(run, T_td=320.0, dt=0.1, m=2, hole=None):
    """Time-resolved horizon absorption of a run's own packet from its stored band-limited spectrum (probe at r* = -20 M; time = probe time of the run,
    i.e. stored time base + t_shift).  Returns the normalised cumulative profiles of the k > 0 / k < 0 energy and angular-momentum fluxes and their totals."""
    d = np.load(f'{run}/echo_spectra.npz'); P = json.load(open(f'{run}/params.json')); B = json.load(open(f'{run}/params_for_backreaction.json'))
    # hole = 'pre_absorption_mapping' block of a settled-remnant run: the packet field of the run is absorbed by the progenitor (M_i = M_f/ratio, chi_pre);
    # frequencies, times and energies are then in units of M_i and the flux weights are those of the progenitor (as in echo_common.progenitor)
    u = 1.0 if hole is None else hole['ratio']; eps = 1.0 if hole is None else hole.get('eps_E_cap', 1.0)
    a = P['chif'] if hole is None else hole['chi_pre']; rp = 1 + np.sqrt(1 - a*a); mOm = m*a/(2*rp); w = d['omega']/u; I = d['incident_psi4_spectrum_rstar_m20']; tsh = (max(0.0, -B['tau0_M']) + 2.0)*u
    al = ec.alpha_H(w, a); de = al*np.abs(I)**2/w**2; E_RD = eps*u*P['E_RD_phys_Msun']/P['Mf']; c = E_RD/np.sum(np.abs(de)); k = w - mOm
    Ep, Em = c*de[de > 0].sum(), -c*de[de < 0].sum(); Jp, Jm = c*(m/w*de)[de > 0].sum(), -c*(m/w*de)[de < 0].sum()
    wE = np.sqrt(np.abs(al))/w; wJ = wE*np.sqrt(m/w); t = np.arange(0.0, T_td + dt/2, dt); X = I*np.exp(1j*w*tsh)           # probe time base
    prof = lambda wt, sel: _cum(np.abs(_series(w, np.where(sel, wt*X, 0), t))**2)
    gEp, gEm, gJp, gJm = prof(wE, k > 0), prof(wE, k < 0), prof(wJ, k > 0), prof(wJ, k < 0)
    return dict(t=t, a=a, mOm=mOm, Ep=Ep, Em=Em, Jp=Jp, Jm=Jm, gEp=gEp, gEm=gEm, gJp=gJp, gJm=gJm, g=(Ep*gEp + Em*gEm)/(Ep + Em), t_shift=tsh, P=P, B=B, band=(float(w[0]), float(w[-1])))

def trajectory(pre, MAP, m=2):
    """Hole state versus arrival time v (probe time of the pre-absorption run), in units of the ORIGINAL mass M_f; ends at the equal-area mapping MAP."""
    pr = absorption_profile(pre, hole=MAP if MAP.get('settled_is_remnant') else None); a = pr['a']; rp = 1 + np.sqrt(1 - a*a); t = pr['t']
    dM = pr['Ep']*pr['gEp'] - pr['Em']*pr['gEm']; dJ = pr['Jp']*pr['gJp'] - pr['Jm']*pr['gJm']
    M = 1 + dM; J = a + dJ; chi = J/M**2; av = J/M; rpv = M + np.sqrt(M**2 - av**2); rmv = M - np.sqrt(M**2 - av**2)
    mOm = m*av/(rpv**2 + av**2); TH = (rpv - rmv)/(4*np.pi*(rpv**2 + av**2)); A = 4*np.pi*(rpv**2 + av**2); A0 = 4*np.pi*(rp**2 + a*a)
    area_dip = float(-np.minimum(np.diff(A), 0).sum()/(A[-1] - A0)); A = np.maximum.accumulate(A); dA = A - A0
    j0 = int(np.argmax(dA > 0)); idx = np.unique(np.concatenate([np.searchsorted(dA, np.geomspace(max(dA[j0], 1e-13), dA[-1], 240)), [len(A) - 1]])); idx = idx[idx < len(A)]
    rse = np.array([ec.rstar_of_r(brentq(lambda r: ec.area_BL_sphere(r, a, 1.0) - A[i], rp*(1 + 1e-15), rp + 1.0, xtol=1e-16, rtol=1e-15), a, 1.0) for i in idx])
    rs_eq = np.interp(t, t[idx], rse)                                                # r*(r_eq(v)) in the original geometry; before the first absorption: thinnest layer resolved
    err = dict(chi=float(chi[-1] - MAP['chi_post']), mOm=float(mOm[-1] - MAP['mOmH_post_pre_units']), area_dip=area_dip)
    assert abs(err['chi']) < 5e-5 and abs(err['mOm']) < 5e-5, f'trajectory of {pre} does not end at the equal-area mapping of the post-absorption run: {err}'
    return dict(t=t, g=np.maximum.accumulate(pr['g']), M=M, chi=chi, mOm=mOm, TH=TH, rs_eq=rs_eq, mOm0=pr['mOm'], a0=a, end_error=err, z=pr['P'].get('redshift', 0.0) or 0.0,
                net_over_gross=float((pr['Ep'] - pr['Em'])/(pr['Ep'] + pr['Em'])), profile=pr)

class Adiabatic:
    """Time-sliced first reflection and later bounces for one post-absorption run (and its pre-absorption run).  Units of all returned quantities: M' (settled mass)."""
    def __init__(self, post, t0=-200.0, t1=500.0, dt=0.5, tap=0.04, m=2):
        post = _resolve(post); d = np.load(f'{post}/echo_spectra.npz'); prm = json.load(open(f'{post}/params_for_backreaction.json')); P = json.load(open(f'{post}/params.json'))
        MAP = prm['pre_absorption_mapping']; self.pre = post if MAP.get('settled_is_remnant') else _resolve(MAP['run']); self.post = post; self.prm = prm; self.P = P; self.MAP = MAP; self.ratio = MAP['ratio']; self.m = m
        self.T = trajectory(self.pre, MAP, m); T_ = self.T; wf = d['omega']; kf = d['k']; self.wf = wf; self.mOm = float(wf[0] - kf[0]); self.TH = prm['T_H_over_Minv']; self.chif = prm['chi_f']
        self.z = P.get('redshift', 0.0) or 0.0; self.dt = dt
        # packet of the post-absorption run: a(t) in its stored time base, absorbed gross fraction in its probe time
        a_p = d['A_trans']*d['incident_psi4_spectrum_rstar_m20']; x = np.clip((wf - wf[0])/tap, 0, 1); y = np.clip((wf[-1] - wf)/tap, 0, 1); tp_ = (0.5 - 0.5*np.cos(np.pi*x))*(0.5 - 0.5*np.cos(np.pi*y))
        t = np.arange(t0, t1, dt); a = _series(wf, a_p*tp_, t); keep = np.abs(a) > 1e-9*np.abs(a).max(); t, a = t[keep], a[keep]
        pk = absorption_profile(post); gpk = np.interp(t + pk['t_shift'], pk['t'], np.maximum.accumulate(pk['g']), left=0.0, right=1.0); v = np.interp(gpk, T_['g'], T_['t'])
        if MAP.get('settled_is_remnant'): v = (t + pk['t_shift'])*MAP['ratio']; gpk = np.interp(v, T_['t'], T_['g'], left=0.0, right=1.0)   # same field: arrival time directly (probe time in units of M_i)
        f = lambda key: np.interp(v, T_['t'], T_[key]); u = self.ratio
        self.t, self.a, self.g, self.v = t, a, gpk, v; self.Mj, self.chij, self.rseq = f('M'), f('chi'), f('rs_eq')            # M_j in units of M_f; r*(r_eq) in units of M_f
        self.mOmj, self.THj = f('mOm')*u, f('TH')*u                                                                        # in units of 1/M'
        self.ap = (lambda w_, a_=CubicSpline(wf, a_p.real), b_=CubicSpline(wf, a_p.imag): a_(w_) + 1j*b_(w_)); self.tap = CubicSpline(wf, tp_)
        # later bounces: settled-hole barrier reflectivity and the horizon-energy spectrum of the first arrival (gross integral = E_RD/M')
        sq = d['sqrt_fin_over_fout']; Rs = d['R_in_SN']*sq; self.Rs = (lambda w_, a_=CubicSpline(wf, Rs.real), b_=CubicSpline(wf, Rs.imag): a_(w_) + 1j*b_(w_))
        de = ec.alpha_H(wf, self.chif)*np.abs(d['incident_psi4_spectrum_rstar_m20'])**2/wf**2; self.e1 = (wf, de*(P['E_RD_phys_Msun']/P['Mf'])/np.sum(np.abs(de))/(wf[1] - wf[0]))
        self._F = {}; self._lay = None
    # ---- mass-dependent pieces (only through the logarithm of the Planck wall)
    def walls(self, M_msun, M_wall_msun=None):
        """k_c,j [1/M'], Planck wall of the hole at each slice and of the settled hole [M']"""
        Mw = M_msun if M_wall_msun is None else M_wall_msun; u = self.ratio; Mpre, Mwpre = M_msun/u, Mw/u
        rs_w0 = ec.wall_rstar(Mpre, self.T['a0'], Mwpre); L = self.rseq - rs_w0
        rsw = np.array([ec.wall_rstar(Mpre*M_, c_, Mwpre*M_)*M_ for M_, c_ in zip(self.Mj, self.chij)])/u
        return np.pi/L*u, rsw, ec.wall_rstar(M_msun, self.chif, Mw)
    def band(self, M_msun, M_wall_msun=None, pad=1.31, kc_scale=1.0):
        kc, _, _ = self.walls(M_msun, M_wall_msun); kcm = kc_scale*kc.max()
        return max(self.mOmj.min() - pad*kcm, self.wf[0]), min(self.mOmj.max() + pad*kcm, self.wf[-1])
    def surface_factor(self, w, M_msun, M_wall_msun=None, kind='raised-cosine', kc_scale=1.0, kc_at='arrival', fast_phase=True, chunk=4000, **kw):
        """R_1(w): effective surface factor of the first reflection (relative to the in-going amplitude).  fast_phase=False removes exp(-2i(w - mOm') r*_wall')."""
        kc, rsw, rse = self.walls(M_msun, M_wall_msun); kc = kc_scale*(kc if kc_at == 'arrival' else np.full_like(kc, kc[-1])); w = np.asarray(w, float); out = np.zeros(len(w), complex)
        c0 = self.a*self.dt
        for i in range(0, len(w), chunk):
            ww = w[i:i+chunk][None, :]; k = ww - self.mOmj[:, None]
            Fj = np.exp(-np.abs(k)/(2*self.THj[:, None]))*ec.window(k, kc[:, None], kind, **kw)*np.exp(1j*ww*self.t[:, None] - 2j*(ww - self.mOm)*(rsw[:, None] - rse))
            out[i:i+chunk] = c0 @ Fj
        out = out/self.ap(w)
        return out*np.exp(-2j*(w - self.mOm)*rse) if fast_phase else out
    def identity_error(self, w):
        """max |sum_j a(t_j) e^{i w t_j} dt / a_p(w) - 1|: the slices rebuild the packet"""
        s = np.array([np.sum(self.a*self.dt*np.exp(1j*x*self.t)) for x in w]); return float(np.abs(s/self.ap(w) - 1).max())
    def filter(self, w, M_msun, M_wall_msun=None, kind='raised-cosine', kc_scale=1.0, dw=1e-5, **kw):
        """F(w) = R_1(w) / [exp(-|k'|/2T_H') exp(-2i k' r*_wall')]: multiplies the unfiltered first reflection of the settled hole.  Smooth in w (no fast phase):
        computed on an internal grid of step dw across the band and interpolated; zero outside the band."""
        pad = 1.31 if kind in ('raised-cosine', 'top-hat') else 6.0; key = (float(M_msun), None if M_wall_msun is None else float(M_wall_msun), kind, float(kc_scale), dw, tuple(sorted(kw.items())))
        if key not in self._F:
            lo, hi = self.band(M_msun, M_wall_msun, pad, kc_scale); g = np.arange(lo, hi + dw, dw); R = self.surface_factor(g, M_msun, M_wall_msun, kind, kc_scale, fast_phase=False, **kw)
            Fg = R/np.exp(-np.abs(g - self.mOm)/(2*self.TH)); self._F[key] = (lo, hi, CubicSpline(g, Fg.real), CubicSpline(g, Fg.imag))
            if len(self._F) > 400: self._F.pop(next(iter(self._F)))
        lo, hi, fr, fi = self._F[key]; w = np.asarray(w, float); ok = (w >= lo) & (w <= hi); out = np.zeros(w.shape, complex); out[ok] = fr(w[ok]) + 1j*fi(w[ok]); return out
    # ---- later bounces: the same rule at every bounce
    def _layer_table(self):
        """r*(r_eq) of the settled hole versus the relative area increase (the layer formed when the settled hole absorbs a returning wave)"""
        if self._lay is None:
            a = self.chif; rp = 1 + np.sqrt(1 - a*a); A0 = 4*np.pi*(rp**2 + a*a); x = np.geomspace(1e-12, 0.2, 220)
            r = np.array([ec.rstar_of_r(brentq(lambda r_: ec.area_BL_sphere(r_, a, 1.0) - A0*(1 + x_), rp*(1 + 1e-15), rp + 1.5, xtol=1e-16, rtol=1e-15), a, 1.0) for x_ in x])
            self._lay = (np.log(x), r)
        return self._lay
    def layer_kc(self, dM, dJ, rs_wall):
        a = self.chif; rp = 1 + np.sqrt(1 - a*a); Mn = 1 + dM; an = (a + dJ)/Mn; rpn = Mn + np.sqrt(Mn**2 - an**2); x = (rpn**2 + an**2)/(rp**2 + a*a) - 1
        if x <= 1e-15: return np.inf, np.nan, x
        lx, r = self._layer_table(); q = np.log(x); L = (np.interp(q, lx, r) if q >= lx[0] else r[0] + (q - lx[0])*(r[8] - r[0])/(lx[8] - lx[0])) - rs_wall      # below the table: r* is linear in ln(dA)
        return np.pi/L, L, x
    def train(self, w, R1, M_msun, M_wall_msun=None, phi0s=(0.0,), mode='same', Nmax=600, kind='raised-cosine', weight=None, record_N=None):
        """Later bounces on the settled hole.  w: uniform grid; R1: first-reflection surface factor on it (with the fast phase).
        Returns the total surface factor [phi0, w] = R_1 + sum_{n>=2} rho_n e^{i(n-1) phi0} and a summary (flat-noise SNR gain over phi0, layers, echo energies).
        mode 'same': escape filter of the layer formed at each bounce (model of the paper); 'once': filter on the first reflection only."""
        Mw = M_msun if M_wall_msun is None else M_wall_msun; rsw = ec.wall_rstar(M_msun, self.chif, Mw); k = w - self.mOm; Rs = self.Rs(w); dw = w[1] - w[0]; e1 = np.interp(w, *self.e1, left=0.0, right=0.0)
        Wb = np.exp(-np.abs(k)/(2*self.TH))*np.exp(-2j*k*rsw); rho = Rs*R1; phi0s = np.atleast_1d(phi0s); acc = np.repeat(R1.astype(complex)[None, :], len(phi0s), 0); a0 = float(np.abs(R1).max())
        nT = np.ones(len(w)) if weight is None else weight; e_first = np.sum(nT*np.abs(R1)**2); en_out = [1.0]; lay = []; n_t = 0
        rec = {1: np.ones(len(phi0s))} if record_N else {}                      # SNR gain after N reflections in total (N = 1: first reflection alone)
        for n in range(2, Nmax + 2):
            en = e1*np.abs(rho)**2; dM = np.sum(en)*dw; dJ = np.sum(self.m/w*en)*dw
            if mode == 'same':
                kc_n, L_n, dA = self.layer_kc(dM, dJ, rsw); S = ec.window(k, kc_n, kind) if np.isfinite(kc_n) else 1.0
                if n <= 6: lay.append(dict(bounce=n, gross_E_over_M=float(np.sum(np.abs(en))*dw), net_E_over_M=float(dM), kc=float(kc_n), Lstar=float(L_n), dA_rel=float(dA)))
            else: S = 1.0
            rho_out = Wb*S*rho; rho = Rs*rho_out; n_t += 1; en_out.append(float(np.sum(nT*np.abs(rho_out)**2)/e_first))
            acc += rho_out[None, :]*np.exp(1j*(n - 1)*phi0s)[:, None]
            if record_N and n in record_N: rec[n] = np.sqrt(np.sum(nT[None, :]*np.abs(acc)**2, 1)/e_first)
            if np.abs(rho_out).max() < 1e-6*a0: break
        g = np.sqrt(np.sum(nT[None, :]*np.abs(acc)**2, 1)/e_first)
        return acc, dict(gain=g.tolist(), gain_min=float(g.min()), gain_median=float(np.median(g)), gain_max=float(g.max()), n_terms=n_t, layers=lay, echo_energy_rel_first=en_out[:12],
                         gain_vs_N={int(n_): v.tolist() for n_, v in rec.items()})

def get(post):
    """cached Adiabatic object of a post-absorption run directory"""
    key = os.path.abspath(_resolve(post))
    if key not in _CACHE: _CACHE[key] = Adiabatic(key)
    return _CACHE[key]
