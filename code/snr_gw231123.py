#!/usr/bin/env python
"""Face-on optimal SNR of the backreaction-filtered echo for the GW231123-like run (paper conventions: rho^2 = 4 int |h+~|^2/S_n,
|h+~|^2 = |h~|^2/4 face-on, zero-phase raised-cosine filter; single reflection and re-formed Boltzmann surface N -> inf over phi0), all ground detectors.
LIGO entries (aLIGO O4, aLIGO design, A+) are the Hanford-Livingston network (echo_common.all_psds: effective noise S_n/W^2); the others a single interferometer.
Usage: python snr_gw231123.py [run] [observed network SNR of the IMR signal, used to scale the echo/IMR ratio]"""
import os, sys, json, warnings; warnings.filterwarnings('ignore')
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
import numpy as np
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
from pycbc.waveform import get_td_waveform
import pycbc.psd as ppsd
O = sys.argv[1] if len(sys.argv) > 1 else '../runs/GW231123'; RHO_OBS = float(sys.argv[2]) if len(sys.argv) > 2 else 20.7
d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
ZS = P.get('redshift', 0.0); SRC = P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); FLOW = P.get('f_lower', 20.0)
wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq = d['sqrt_fin_over_fout']; I_in = d['incident_psi4_spectrum_rstar_m20']
S_E = d['echo_psi4_spectrum_equalE']; R_B0 = d['R_wall']
Mf, chif, rs_wall0, rs_p, TH = prm['M_f_Msun'], prm['chi_f'], prm['rstar_wall_M'], prm['rstar_ref_M'], prm['T_H_over_Minv']; mOm = float(wf[0] - kf[0])
a_in0 = Atr*I_in*np.exp(1j*kf*rs_p); W0 = R_B0*np.exp(-2j*kf*rs_wall0)*sq; j0 = np.argmin(np.abs(kf - 0.02)); scaleE = (S_E*(1 - R_in*W0)/(T*W0*a_in0))[j0].real
br = ec.backreaction_net(prm, Mf, chif, P['E_RD_phys_Msun']/Mf, prm['J_over_E_spectral'], 1.0, M_wall_msun=ec.wall_mass(Mf, ZS)); kc = br['kc']; rsw = ec.wall_rstar(Mf, chif, ec.wall_mass(Mf, ZS))
def cspl(v): return (lambda x, a=CubicSpline(wf, v.real), b=CubicSpline(wf, v.imag): a(x) + 1j*b(x))
k_ = np.arange(-1.31*kc, 1.31*kc, 1e-7); w_ = mOm + k_
Tg, Rs, ag, sg = cspl(T)(w_), cspl(R_in*sq)(w_), cspl(a_in0)(w_), CubicSpline(wf, sq)(w_); S = ec.window(k_, kc, 'raised-cosine')
def H(wall, phi0=0.0, N=0):
    Rw = np.exp(-np.abs(k_)/(2*TH)) if wall == 'B' else np.ones_like(k_)
    W = Rw*np.exp(1j*phi0)*np.exp(-2j*k_*rsw); loop = Rs*W; h = Tg*W*sg*ag*scaleE*S*(-2/w_**2)           # FT of h/|h|_peak (u in M)
    if N == -1: h = h/(1 - loop)
    elif N > 0: h = h*(1 - loop**N)/(1 - loop)
    return h
# IMR (detector-frame masses, source distance) and its peak
hp, hc = get_td_waveform(approximant='IMRPhenomT', mass1=SRC[0]*(1 + ZS), mass2=SRC[1]*(1 + ZS), spin1z=SRC[2], spin2z=SRC[3], distance=SRC[4], inclination=0.0, coa_phase=0.0, delta_t=1/8192, f_lower=FLOW)
hpk = float(np.abs(hp.numpy() - 1j*hc.numpy()).max()); Ms = Mf*4.925491025543576e-06
PS = ec.all_psds(HERE); DETS = ['aLIGO O4', 'aLIGO design', 'A+', 'Adv. Virgo', 'KAGRA', 'ET-D', 'CE']
def snr_echo(h, fP, SP):
    f = w_/(2*np.pi*Ms); ok = (f > fP[0]) & (f < fP[-1]); hf = hpk*Ms*np.abs(h[ok]); return float(np.sqrt(4*0.25*np.trapezoid(hf**2/np.interp(f[ok], fP, SP), f[ok])))
def snr_imr(fP, SP):
    x = hp.copy(); x.resize(int(2**np.ceil(np.log2(len(x)))*4)); ff = np.fft.rfftfreq(len(x), d=x.delta_t); X = np.fft.rfft(x.numpy())*x.delta_t
    ok = (ff >= fP[0]) & (ff <= fP[-1]); return float(np.sqrt(4*np.trapezoid(np.abs(X[ok])**2/np.interp(ff[ok], fP, SP), ff[ok])))
phis = np.linspace(0, 2*np.pi, 2048, endpoint=False); out = dict(n_phi=2048, run=O, chi_f=chif, M_f_det=Mf, f_H_Hz=mOm/(2*np.pi*Ms), f_c_Hz=kc/(2*np.pi*Ms), L_star_M=br['Lstar'], h_peak=hpk, D_L_Mpc=SRC[4], z=ZS,
                                                                eps_equal_psi4_net=P.get('E_H_over_E_RD_equalPhi'), eps_equal_psi4_gross=P.get('E_Hgross_over_E_RD_equalPhi'),
                                                                E_net_over_gross=P.get('E_net_over_gross'), normalisation='gross absorbed energy = E_RD', rho_obs_network=RHO_OBS, hl_W2_opt=ec.hl_network()['W2_opt'],
                                                                ligo='aLIGO O4, aLIGO design, A+ = Hanford-Livingston network (quadrature sum, best sky position); other detectors single interferometer, F+ = 1')
_h0 = H('B'); _b = Rs*np.exp(-np.abs(k_)/(2*TH))*np.exp(-2j*k_*rsw); _ab, _arg = np.abs(_b), np.angle(_b)
def snr_reformed_phases(fP, SP):
    """re-formed (N -> inf) SNR for every surface phase of phis: same integrand and trapezoid weights as snr_echo, with |1 - loop e^{i phi0}|^2 = 1 + |b|^2 - 2|b| cos(phi0 + arg b)"""
    f = w_/(2*np.pi*Ms); ok = (f > fP[0]) & (f < fP[-1]); fo = f[ok]; y = (hpk*Ms*np.abs(_h0[ok]))**2/np.interp(fo, fP, SP); wq = np.zeros_like(y); d_ = np.diff(fo); wq[:-1] += d_/2; wq[1:] += d_/2
    yw = y*wq; ab, arg = _ab[ok], _arg[ok]; c0 = 1 + ab**2; v = np.empty(len(phis))
    for j_ in range(0, len(phis), 32): v[j_:j_ + 32] = np.sqrt(4*0.25*(yw[None, :]/(c0[None, :] - 2*ab[None, :]*np.cos(phis[j_:j_ + 32, None] + arg[None, :]))).sum(1))
    return v
for nm in DETS:
    fP, SP = PS[nm]; r = dict(IMR_h_plus=snr_imr(fP, SP), survivor_B=snr_echo(H('B'), fP, SP))
    v = snr_reformed_phases(fP, SP); r['reformed_B_Ninf'] = dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()), median_72=float(np.median(v[::len(phis)//72 + (len(phis) % 72 > 0)])), check_phi0=float(abs(v[0]/snr_echo(H('B', 0.0, -1), fP, SP) - 1)))
    r['ratio_survivor_to_IMR'] = r['survivor_B']/r['IMR_h_plus']; r['ratio_reformed_to_IMR'] = r['reformed_B_Ninf']['median']/r['IMR_h_plus']
    out[nm] = r
out['scaled_to_observed'] = {k: dict(survivor=out['aLIGO O4']['ratio_survivor_to_IMR']*RHO_OBS, reformed=out['aLIGO O4']['ratio_reformed_to_IMR']*RHO_OBS) for k in ('aLIGO O4',)}
json.dump(out, open(f'{O}/snr_ground_detectors.json', 'w'), indent=1); print(json.dumps({k: (v if not isinstance(v, dict) else {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}) for k, v in out.items()}, indent=0))
