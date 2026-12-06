#!/usr/bin/env python
"""summarize_numbers.py -- print the headline numbers quoted in the draft from a pipeline output folder, so they can be checked against the .tex.
Usage: python summarize_numbers.py --out ../precomputed_out [--figdir ../paper/figures]"""
import os, json, csv, argparse, numpy as np
import sys as _sys; _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import echo_common as ec
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='out'); ap.add_argument('--figdir', default='figures'); A = ap.parse_known_args()[0]
O = A.out; P = json.load(open(f'{O}/params.json')); B = json.load(open(f'{O}/params_for_backreaction.json')); S = np.load(f'{O}/echo_spectra.npz')
Mf_s = P['Mf']*4.925491025543576e-06; u = S['u']; he = S['h_echo_equalE']; sc = ec.source_peak_strain(P)      # face-on peak strain of the run's source at 410 Mpc (detector-frame masses)
print(f"remnant: M_f = {P['Mf']:.3f} Msun, chi_f = {P['chif']:.4f};  Kerr M*w220 = {P['w220'][0]:.5f}{P['w220'][1]:+.5f}i;  fit M*w = {P['fit_w220'][0]:.5f}-{P['fit_w220'][1]:.5f}i (30-120 M)")
print(f"window: ramp {P['tau0']:+.1f} M .. {P['tau0']+P['wlen']:+.1f} M (centre {P['tau0']+P['wlen']/2:+.1f} M), data end {P['tau_end']:.1f} M;  E_RD = {P['E_RD_phys_Msun']:.3f} Msun = {100*P['E_RD_phys_Msun']/P['Mf']:.2f}% of M_f;  E_H/E_RD (equal-Phi injection) = {P['E_H_over_E_RD_equalPhi']:.4f}")
print("leak scan  E_leak/E_H:", {s[0]: f"{s[3]:.2e}" for s in P['scan']})
print(f"Delta t_echo = {P['dt_echo_M']:.1f} M = {P['dt_echo_s']:.4f} s;  max loop gain: see pipeline log")
pk = []
for n in range(1, 5):
    sel = (u > n*P['dt_echo_M']-300) & (u < n*P['dt_echo_M']+400); j = np.argmax(np.abs(he)*sel); pk.append((np.abs(he[j]), u[j]*Mf_s))
print("echo peaks (eps_E=1)  fraction of merger peak:", [f"{100*p:.2f}%" for p, t in pk], " times [s]:", [f"{t:.3f}" for p, t in pk], " strain:", [f"{p*sc:.2e}" for p, t in pk])
det = list(csv.DictReader(open(f'{O}/echo_detectability.csv'))); g = lambda d, M, k: float(next(r[k] for r in det if r['detector'] == d and abs(float(r['M_msun'])-M) < 1e-6))
for M in (30, 67, 130, 300, 800): print(f"echo SNR M_f={M:4d}:", {d.split()[0]: f"{g(d, M, 'snr_echo'):.3g} ({100*g(d, M, 'ratio'):.1f}% of IMR)" for d in ('aLIGO (design)', 'Einstein Telescope (ET-D)', 'Cosmic Explorer')})
print("SNR-8 reach at 67 Msun [Mpc]:", {d.split()[0]: f"{g(d, 67, 'D_echo8_Mpc'):.0f}" for d in ('aLIGO (design)', 'Einstein Telescope (ET-D)', 'Cosmic Explorer')})
print("LISA @3 Gpc echo SNR:", {M: f"{g('LISA (4 yr)', M, 'snr_echo'):.0f}" for M in (3e5, 1e6, 3e6, 1e7)})
br = list(csv.DictReader(open(f'{O}/backreaction/backreaction_detectability.csv'))); gb = lambda d, M, k: float(next(r[k] for r in br if r['detector'] == d and abs(float(r['M_msun'])-M) < 1e-6))
print(f"backreaction: L* = {gb('CE', 67, 'L_star_M'):.1f} M, k_c = {gb('CE', 67, 'k_c_per_M'):.5f}/M, f_c = {gb('CE', 67, 'f_c_Hz'):.2f} Hz  (L* at 1e6 Msun = {gb('LISA', 1e6, 'L_star_M'):.1f} M)")
dets = ['aLIGO O4', 'aLIGO design', 'A+', 'Adv. Virgo', 'KAGRA', 'ET-D', 'CE']
for M in (67, 130, 300, 800, 2000): print(f"survivor SNR M_f={M:4d}:", {d: f"{gb(d, M, 'snr_survivor_BR'):.3g}" for d in dets})
print("survivor SNR space @3 Gpc:", {d: [f"{gb(d, M, 'snr_survivor_BR'):.3g}" for M in Ms] for d, Ms in (('LISA', (1e6, 3e6, 1e7, 3e7)), ('Taiji', (1e6, 3e6, 1e7, 3e7)), ('TianQin', (1e6, 3e6, 1e7)), ('DECIGO', (1e4, 3e4, 1e5, 3e5, 1e6)))})
f7 = f'{A.figdir}/fig7_numbers.json'
if os.path.exists(f7):
    F = json.load(open(f7)); print(f"survivor: peak/merger peak = {F['survivor_peak_over_hpeak']:.2e} ({100*F['survivor_peak_over_hpeak']/F['first_echo_peak']:.2f}% of first echo), escaping energy fraction = {F['escaping_energy_fraction']:.2e}, k_c = {F['k_c']:.5f}, L* = {F['L_star']:.1f}")

# =====================================================================================================================================
# Additional diagnostics: every number quoted in the text that is not a direct table lookup is recomputed here from the stored outputs
# =====================================================================================================================================
import pickle
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
print("\n---- extra diagnostics (recomputed from the stored outputs) ----")
BAR = ec.barrier_list(pickle.load(open(f'{O}/barrier_grid.pkl', 'rb'))); m = 2; OmH = P['OmH']; rp = P['r_plus']; chif = P['chif']; a = chif; M = 1.0
TD = np.load(f'{O}/td_run.npz'); rm = M - np.sqrt(M**2 - a**2)
print(f"time-domain run (injection 5 M inside light ring): max|Phi| at r*=+150: {np.abs(TD['Phi_far']).max():.2e};  max|Phi| at r*=-100: {np.abs(TD['Phi_hor']).max():.3f}")
kk = np.array([b['k'] for b in BAR]); TT = np.array([b['T'] for b in BAR]); GG = np.array([b['Gamma'] for b in BAR]); o = np.argsort(kk); kk, TT, GG = kk[o], TT[o], GG[o]
i0 = np.argmin(np.abs(kk)); print(f"zero of T: |T(k={kk[i0]:+.1e})| = {abs(TT[i0]):.2e}")
ip_, im_ = np.argmin(np.abs(kk - 0.001)), np.argmin(np.abs(kk + 0.001)); dph = np.angle(TT[ip_]/TT[im_]); print(f"phase jump of T across k=0 (k=-0.001 -> +0.001): {abs(dph):.2f} rad")
pos = (kk > 0.0005) & (kk < 0.021); neg = (kk < -0.0005) & (kk > -0.021)
print(f"|T| ~ |k|^p:  p(k>0) = {np.polyfit(np.log(kk[pos]), np.log(np.abs(TT[pos])), 1)[0]:.2f},  p(k<0) = {np.polyfit(np.log(-kk[neg]), np.log(np.abs(TT[neg])), 1)[0]:.2f}")
sel = np.abs(kk) <= 0.012; X = np.vstack([kk[sel], kk[sel]**2]).T; cf, *_ = np.linalg.lstsq(X, GG[sel], rcond=None)
print(f"greybody factor near threshold: Gamma = g1*k + g2*k^2 with g1 = {cf[0]:.3f} M, g2 = {cf[1]:.2f} M^2 (fit |k|<=0.012);  Gamma/k at k=+0.004, +0.02: {GG[np.argmin(np.abs(kk-0.004))]/kk[np.argmin(np.abs(kk-0.004))]:.3f}, {GG[np.argmin(np.abs(kk-0.02))]/kk[np.argmin(np.abs(kk-0.02))]:.3f}")
fo = np.array([b['f_out']/b['f_in'] for b in BAR])[o]; print(f"f_out/f_in at k={kk[i0]:+.1e}: {fo[i0]:.4f};  at k=+-0.02: {fo[np.argmin(np.abs(kk-0.02))]:.3f}, {fo[np.argmin(np.abs(kk+0.02))]:.3f}")
# ---- spheroidal eigenvalue and horizon-flux factor (copied from the pipeline) to get E_H of the incident packet
from sympy.physics.wigner import wigner_3j
from sympy import N as symN
s_ = -2
def cos_matrix(s, m_, lmin, lmax):
    ls = list(range(lmin, lmax+1)); n = len(ls); C1 = np.zeros((n, n)); C2 = np.zeros((n, n))
    def Pm(lp, l, L): return float(symN((-1)**(m_+s)*np.sqrt((2*l+1)*(2*lp+1))*wigner_3j(l, L, lp, -m_, 0, m_)*wigner_3j(l, L, lp, s, 0, -s)))
    for i, lp in enumerate(ls):
        for j, l in enumerate(ls): C1[i, j] = Pm(lp, l, 1); C2[i, j] = (1.0 if lp == l else 0.0)/3 + 2*Pm(lp, l, 2)/3
    return np.array(ls), C1, C2
ls, C1, C2 = cos_matrix(s_, m, 2, 12); Dm = np.diag([l*(l+1) - s_*(s_+1) for l in ls]).astype(complex)
def lam_of_w(w):
    aw = a*w; ev = np.linalg.eigvals(Dm - aw**2*C2 + 2*aw*s_*C1); A_ = ev[np.argmin(np.abs(ev-4))].real; return A_ + aw**2 - 2*a*m*w
def TS2(lam, w): return ((lam+2)**2 + 4*a*w*m - 4*a**2*w**2)*(lam**2 + 36*a*w*m - 36*a**2*w**2) + (2*lam+3)*(96*a**2*w**2 - 48*a*w*m) + 144*w**2*(M**2 - a**2)
epsH = np.sqrt(M**2 - a**2)/(4*M*rp)
def alpha_H(w):
    w = np.atleast_1d(w); k = w - m*OmH; lam = np.array([lam_of_w(x) for x in w])
    return 256*(2*M*rp)**5*k*(k**2 + 4*epsH**2)*(k**2 + 16*epsH**2)*w**3/TS2(lam, w)
wf, kf = S['omega'], S['k']; dw = wf[1]-wf[0]; I_in = S['incident_psi4_spectrum_rstar_m20']; scaleE = B['scaleE']
E_H0 = np.sum(alpha_H(wf)*np.abs(I_in)**2/(4*np.pi*wf**2*rp**2))*dw/(2*np.pi)
E_echo_unscaled = np.sum(np.abs(S['echo_psi4_spectrum_equalE']/scaleE)**2/wf**2)*dw/(2*np.pi)/(4*np.pi)
print(f"E_H/E_RD (equal-Phi) check: {E_H0/(E_H0*scaleE**2):.4f} (= 1/scaleE^2 = {1/scaleE**2:.4f});  total echo energy / E_in = {E_echo_unscaled/E_H0:.4f}")
# ---- echo-by-echo spectra
rs_wall = B['rstar_wall_M']; R_B, sq, T_, R_in, Atr = S['R_wall'], S['sqrt_fin_over_fout'], S['T_SN_to_psi4inf'], S['R_in_SN'], S['A_trans']
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import echo_common as _ect; taper = _ect.edge_taper(wf)        # edge tapers at the ends of the stored frequency grid (0.25-0.28 and 0.70-0.75 for the GW150914-like run; the grid follows the threshold with spin)
a_in0 = Atr*I_in*np.exp(1j*kf*(-20.0)); W = R_B*np.exp(-2j*kf*rs_wall)*sq
echo_n = lambda n: T_*W*(R_in*W)**(n-1)*a_in0*taper*scaleE
def to_time(Sw, uu):
    out = np.zeros(len(uu), complex)
    for i0_ in range(0, len(uu), 2000): us = uu[i0_:i0_+2000]; out[i0_:i0_+2000] = (np.exp(-1j*np.outer(us, wf)) @ (Sw*(-2/wf**2)))*dw/(2*np.pi)
    return out
en = lambda S_: np.sum(np.abs(S_)**2/wf**2)
for n in (2, 3, 4):
    Sn = echo_n(n); lo = en(Sn*(kf < 0))/en(Sn); print(f"echo {n}: energy fraction below / above m*Omega_H = {100*lo:.1f}% / {100*(1-lo):.1f}%")
from scipy.signal import argrelmax, argrelmin
def dip_info(S_, n):
    uu_ = np.arange(n*P['dt_echo_M']-150, n*P['dt_echo_M']+300, 0.5); h_ = to_time(S_, uu_); e_ = np.abs(h_); mx_ = argrelmax(e_, order=20)[0]; mx_ = mx_[e_[mx_] > 0.3*e_.max()]
    if len(mx_) < 2: return dict(depth=0.0, sep=None, uu=uu_, h=h_, mx=mx_, jd=None)
    mn_ = argrelmin(e_[mx_[0]:mx_[-1]], order=5)[0] + mx_[0]; jd_ = mn_[np.argmin(e_[mn_])] if len(mn_) else None
    if jd_ is None: return dict(depth=0.0, sep=None, uu=uu_, h=h_, mx=mx_, jd=None)
    return dict(depth=1 - e_[jd_]/min(e_[mx_[0]], e_[mx_[-1]]), sep=uu_[mx_[-1]]-uu_[mx_[0]], uu=uu_, h=h_, mx=mx_, jd=jd_)
for n in (1, 2, 3, 4):
    d_ = dip_info(echo_n(n), n); print(f"echo {n}: envelope dip depth = {d_['depth']:.2f}" + (f", hump separation {d_['sep']:.0f} M" if d_['sep'] else " (single hump)"))
d3 = dip_info(echo_n(3), 3); wi = -np.gradient(np.unwrap(np.angle(d3['h'])), d3['uu'])
if d3['jd'] is not None: print(f"echo 3 instantaneous frequency: M(w_inst - m*OmH) = {wi[d3['jd']]-m*OmH:+.3f} at the dip, {wi[d3['mx'][0]]-m*OmH:+.3f} and {wi[d3['mx'][-1]]-m*OmH:+.3f} at the two humps")
# controlled spectral experiments on echo 3 (what causes the dip?)
Tm = np.abs(T_); msk = np.abs(kf) < 0.06; Tsm = Tm.copy(); Tsm[msk] = np.interp(kf[msk], [-0.06, 0.06], [Tm[np.argmin(np.abs(kf+0.06))], Tm[np.argmin(np.abs(kf-0.06))]])
def linphase(z): ph = np.unwrap(np.angle(z)); c = np.polyfit(kf, ph, 1); return np.abs(z)*np.exp(1j*np.polyval(c, kf))
e3 = lambda Tx, Rx: Tx*W*(Rx*W)**2*a_in0*taper*scaleE
T_lin, R_lin = linphase(T_), linphase(R_in)
print("echo-3 dip depth: reference %.2f | notch removed (|T| smoothed over |k|<0.06, phase kept) %.2f | phases of T and R_BH flattened (|.| kept) %.2f | both %.2f" % (
      dip_info(e3(T_, R_in), 3)['depth'], dip_info(e3(T_*Tsm/Tm, R_in), 3)['depth'], dip_info(e3(T_lin, R_lin), 3)['depth'], dip_info(e3(T_lin*Tsm/Tm, R_lin), 3)['depth']))
# ---- backreaction geometry for the stored E_RD
E_RD_frac = P['E_RD_phys_Msun']/P['Mf']; wbar = np.sum(wf*np.abs(I_in)**2)/np.sum(np.abs(I_in)**2)
J_over_E = B.get('J_over_E_spectral', m/wbar)
SETTLED = bool((B.get('pre_absorption_mapping') or {}).get('settled_is_remnant'))
print(f"mean frequency of the ingoing packet: M*omega_bar = {wbar:.4f};  spectral J/E = {J_over_E:.4f} (m/omega_bar = {m/wbar:.4f}); (dE - Omega_H dJ)/dE = {B.get('A_over_E', float('nan')):.4f}   [flux weights of the hole of this run]")
EPS_PHI = P.get('E_Hgross_over_E_RD_equalPhi', P['E_H_over_E_RD_equalPhi'])            # equal-psi4 amplitude, gross normalisation (on the hole of this run)
print(f'equal-psi4 eps_E (gross) = {EPS_PHI:.6f}')
if not SETTLED:      # evaluation on the absorbing hole (bracket run): forward mapping from the hole of this run, units of its mass
    def geom(eps, J_E=None, exact=True):
        g_ = ec.backreaction_net(B, P['Mf'], a, E_RD_frac, J_over_E if J_E is None else J_E, eps, exact_area=exact)
        Lprop = quad(lambda r: r/np.sqrt(r**2 - 2*M*r + a**2), rp*(1+1e-14), g_['r_eq'])[0]; Mn = 1 + g_['dM']; an = g_['chi_new']*Mn; rpn = Mn + np.sqrt(Mn**2 - an**2)
        return dict(g_, drp=rpn - rp, r_eq_m_rp=g_['dr_eq'], dA=g_['dA_rel'], Lprop=Lprop)
    for eps in (1.0, EPS_PHI, 1e-3):
        g_ = geom(eps); print(f"eps_E={eps:.3g}: dM={g_['dM']:.3e} M, chi'={g_['chi_new']:.4f}, dr+={g_['drp']:+.2e} M, dA/A={g_['dA']:.2e}, r_eq-r+={g_['r_eq_m_rp']:.2e} M, r*(r_eq)={g_['rs_new']:.2f} M, L*={g_['Lstar']:.1f} M, L_proper={g_['Lprop']:.3f} M, k_c={g_['kc']:.5f}/M, m*Omega_H: {g_['mOmH']:.5f} -> {g_['mOmH_new']:.5f}/M (shift {(g_['mOmH_new']-g_['mOmH'])/g_['kc']:.2f} k_c)")
else:                # default: (M_f, chi_f) is the hole AFTER absorption; geometry of the absorption in the progenitor (M_i, chi_i), all lengths in units of M_f
    _blk = B['pre_absorption_mapping']; _zs = P.get('redshift', 0.0) or 0.0; _I2 = np.abs(I_in)**2; _ell = B.get('ell', 2)
    def geom_inc(dM, dJ, exact=True):
        """Mapping for signed increments (dM, dJ) in units of M_f: progenitor M_i = 1 - dM, J_i = chi_f - dJ; equal-area sphere and layer in the progenitor geometry."""
        Mi = 1 - dM; chii = (a - dJ)/Mi**2; r_ = 1/Mi
        g_ = ec.backreaction(P['Mf']/r_, chii, dM*r_, dJ/dM*r_, 1.0, exact_area=exact, M_wall_msun=ec.wall_mass(P['Mf'], _zs)/r_)          # units of M_i
        rpi = 1 + np.sqrt(1 - chii**2); Lprop = quad(lambda x: x/np.sqrt(x*x - 2*x + chii**2), rpi*(1 + 1e-14), g_['r_eq'])[0]
        return dict(chi_i=chii, M_i=Mi, dM=dM, dJ=dJ, chi_new=g_['chi_new'], dA=g_['dA_rel'], r_eq_m_rp=g_['dr_eq']*Mi, rs_new=g_['rs_new']*Mi, Lstar=g_['Lstar']*Mi, Lprop=Lprop*Mi, kc=g_['kc']/Mi,
                    mOmH=g_['mOmH']/Mi, mOmH_new=g_['mOmH_new']/Mi, rs_wall_i=g_['rs_wall']*Mi, r_eq=g_['r_eq']*Mi)
    def geom(eps=None):
        """eps = None: the stored mapping of the run (eps_E = its cap, 1 unless the progenitor would be over-extremal); otherwise the progenitor is solved again for that eps_E."""
        if eps is None: return dict(geom_inc(_blk['dM_over_Mf'], _blk['dJ_over_Mf2']), eps=_blk['eps_E_cap'], net=_blk['net_over_gross_pre'])
        pg = ec.progenitor(wf, _I2, a, E_RD_frac, m, _ell, eps_E=eps); return dict(geom_inc(pg['eps_E']*E_RD_frac*pg['net_frac'], pg['eps_E']*E_RD_frac*pg['jnet']), eps=pg['eps_E'], net=pg['net_frac'])
    EPS_PHI_ABS = EPS_PHI/_blk['amp_factor']**2*_blk['eps_E_cap']; print(f'equal-psi4 eps_E on the absorbing hole (gross flux onto the progenitor / E_RD) = {EPS_PHI_ABS:.6f}')
    for eps in (None, EPS_PHI_ABS, 1e-3):
        g_ = geom(eps); print(f"settled remnant eps_E={g_['eps']:.3g}: chi_i={g_['chi_i']:.5f}, M_i={g_['M_i']:.5f} M_f, net/gross on the progenitor={g_['net']:+.4f}, dM={g_['dM']:+.3e} M_f, dJ={g_['dJ']:+.3e} M_f^2, chi_settled={g_['chi_new']:.4f}, dA/A={g_['dA']:.2e}, "
                          f"r_eq-r+={g_['r_eq_m_rp']:.2e} M_f, r*(r_eq)={g_['rs_new']:.2f} M_f, L*={g_['Lstar']:.1f} M_f, L_proper={g_['Lprop']:.3f} M_f, k_c={g_['kc']:.5f}/M_f, m*Omega_H: {g_['mOmH']:.5f} -> {g_['mOmH_new']:.5f}/M_f (shift {(g_['mOmH_new']-g_['mOmH'])/g_['kc']:+.2f} k_c)")
    _g0 = geom(); assert abs(_g0['chi_new'] - a) < 1e-7 and abs(_g0['kc'] - _blk['kc_pre_units']*_blk['ratio']) < 1e-9, 'stored mapping does not settle on the remnant'
    _ga = geom_inc(_g0['dM'], m/wbar*_g0['dM'], exact=False); _gb = geom_inc(_g0['dM'], _g0['dJ'], exact=False)
    print(f"prescription variants (stored increments): mean-frequency dJ + 4pi(r^2+a^2) area: L* = {_ga['Lstar']:.2f} M_f, chi_i = {_ga['chi_i']:.4f};  spectral dJ + approximate area: L* = {_gb['Lstar']:.2f} M_f;  spectral dJ + exact area (adopted): L* = {_g0['Lstar']:.2f} M_f")
    _gf = ec.backreaction(P['Mf'], a, E_RD_frac, B['J_over_E_spectral'], 1.0, net_frac=B.get('E_net_over_gross', 1.0), M_wall_msun=ec.wall_mass(P['Mf'], _zs))    # earlier bookkeeping: M_f = hole BEFORE absorption, packet normalised on it
    print(f"earlier bookkeeping (M_f = hole before absorption, forward mapping; violates M_f = M_ADM - E_rad): L* = {_gf['Lstar']:.2f} M_f, k_c = {_gf['kc']:.5f}/M_f, hole would settle at chi = {_gf['chi_new']:.4f}, M = {1 + _gf['dM']:.5f} M_f")
    _gh = geom_inc(E_RD_frac*B.get('E_net_over_gross', 1.0), E_RD_frac*B.get('E_net_over_gross', 1.0)*B['J_over_E_spectral'])                              # not self-consistent: fluxes and normalisation of the remnant itself
    print(f"non-self-consistent variant (flux weights of the remnant instead of the progenitor): chi_i = {_gh['chi_i']:.4f}, L* = {_gh['Lstar']:.2f} M_f, k_c = {_gh['kc']:.5f}/M_f")
# ---- survivor lobes, duration, beat
kc = (geom() if SETTLED else geom(1.0))['kc']; Sw = lambda k, kc, lo=0.7, hi=1.3: np.where(np.abs(k)/kc < lo, 1.0, np.where(np.abs(k)/kc > hi, 0.0, 0.5+0.5*np.cos(np.pi*(np.abs(k)/kc-lo)/(hi-lo))))
S1 = echo_n(1); Sbr = S1*Sw(kf, kc); ap_ = np.abs(Sbr/wf**2); kpos = kf[np.argmax(ap_*(kf > 0))]; kneg = kf[np.argmax(ap_*(kf < 0))]
print(f"survivor spectral lobes at k = {kneg/kc:+.2f} k_c and {kpos/kc:+.2f} k_c  (beat period 2pi/dk = {2*np.pi/(kpos-kneg)*Mf_s:.3f} s)")
u2 = np.arange(0.0, 4000.0, 0.5); hbr = to_time(Sbr, u2); eb = np.abs(hbr); s10 = np.nonzero(eb > 0.1*eb.max())[0]; print(f"survivor: |h|>10% of peak from t = {u2[s10[0]]*Mf_s:.2f} to {u2[s10[-1]]*Mf_s:.2f} s; envelope peak at {u2[np.argmax(eb)]*Mf_s:.3f} s")
r_ = [float(x['ratio']) for x in det if float(x['ratio']) > 1e-3]; print(f"echo/IMR SNR ratio over all detectors and masses (ratio>0.1%): {100*min(r_):.2f}% .. {100*max(r_):.1f}%;  ground-only min/max: {100*min(float(x['ratio']) for x in det if 'LISA' not in x['detector'] and float(x['ratio'])>1e-3):.2f}% .. {100*max(float(x['ratio']) for x in det if 'LISA' not in x['detector']):.1f}%")
print("survivor SNR>=8 mass windows (eps_E=1):", {d: [f"{float(x['M_msun']):.0e}" for x in br if x['detector'] == d and float(x['snr_survivor_BR']) >= 8] for d in ('ET-D', 'CE', 'LISA', 'Taiji', 'TianQin', 'DECIGO')})

# ---- sensitivity of the echo train to the phase offset phi_0 (full geometric series, first four echoes)
uq = np.arange(300.0, 4200.0, 1.0); pk_ph = {}
for ph0 in (0.0, np.pi/2, np.pi):
    Wp = W*np.exp(1j*ph0); Sp = T_*Wp*a_in0*taper*scaleE/(1 - R_in*Wp); hq = np.abs(to_time(Sp, uq))
    pk_ph[ph0] = [hq[(uq > n*P['dt_echo_M']-200) & (uq < n*P['dt_echo_M']+250)].max() for n in (1, 2, 3, 4)]
ref = np.array(pk_ph[0.0]); print("phi_0 sensitivity of the peak of echoes 1-4 (relative change vs phi_0=0):", {f"phi0={k:.2f}": [f"{100*(v/r-1):+.2f}%" for v, r in zip(vals, ref)] for k, vals in pk_ph.items() if k != 0.0})

# ---- Boltzmann first reflection and survivor (packet normalised to gross horizon energy = E_RD)
E_H0g = np.sum(np.abs(alpha_H(wf))*np.abs(I_in)**2/(4*np.pi*wf**2*rp**2))*dw/(2*np.pi)
S1u = echo_n(1)/scaleE; E1u = np.sum(np.abs(S1u)**2/wf**2)*dw/(2*np.pi)/(4*np.pi)
print(f"Boltzmann first echo / E_in(gross) = {E1u/E_H0g:.5f}; net/gross = {E_H0/E_H0g:.4f}")
ua = np.arange(P['dt_echo_M'] - 400, P['dt_echo_M'] + 600, 1.0); print(f"Boltzmann first echo peak / merger peak = {np.abs(to_time(echo_n(1), ua)).max():.5f}")
print(f"escaping energy / first echo = {en(Sbr)/en(S1):.3e}")
_br = list(csv.DictReader(open(f'{O}/backreaction/backreaction_detectability.csv')))
_ft = [float(r['snr_survivor_BR'])/float(r['snr_echo_train_noBR']) for r in _br if float(r['snr_echo_train_noBR']) > 0.1 and float(r['snr_survivor_BR']) > 1e-3]
print(f"survivor/train SNR ratio (train SNR>0.1): {min(_ft):.4f} .. {max(_ft):.4f}")

# ---- mid-echo node of the backreaction survivor (backreaction_dip_figures.py -> dip_numbers.json)
fd = f'{A.figdir}/dip_numbers.json'
if os.path.exists(fd):
    D = json.load(open(fd)); print(f"\n---- survivor node ({D['approximant']}) ----")
    print(f"k_c = {D['k_c']:.5f}/M, L* = {D['L_star']:.1f} M, f_c = {D['f_c_Hz']:.2f} Hz, f_H = {D['f_H_Hz']:.1f} Hz, echo time u_e = {D['u_echo_M']:.1f} M = {D['u_echo_s']:.4f} s")
    print(f"analytic (raised-cosine kernel): x1 = {D['analytic_x_hump']:.3f}, hump separation 2 x1/k_c = {D['analytic_hump_sep_M']:.1f} M = {D['analytic_hump_sep_s']:.4f} s")
    for nm, St in [(k_, v_) for k_, v_ in D['survivor'].items() if k_ == 'Boltzmann']:
        print(f"  {nm:9s}: node at u_e{St['node_time_minus_echo_M']:+.0f} M, hump separation {St['hump_sep_M']:.0f} M = {St['hump_sep_s']:.4f} s, dip depth {St['dip_depth']:.3f}, hump ratio {St['hump_ratio']:.4f}, lobe energy below/above {St['lobe_energy_below_above'][0]:.3f}/{St['lobe_energy_below_above'][1]:.3f}, envelope corr with analytic {D['envelope_corr_with_analytic'][nm]:.4f}")
    print(f"Boltzmann |R_wall| min in escape band {D['RB_min_in_escape_band']:.3f}, at 0.8 k_c {D['RB_at_08kc']:.3f}")
