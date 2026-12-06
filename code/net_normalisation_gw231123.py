#!/usr/bin/env python
"""net_normalisation_gw231123.py -- echo SNR of the GW231123-like source in the LIGO Hanford-Livingston network if the in-going packet is normalised to the
NET energy it delivers to the absorbing hole (int dE_H/dw dw = eps E_RD) instead of the gross one (int |dE_H/dw| dw = E_RD, convention of the paper).

Bookkeeping of the paper: the IMR remnant (M_f, chi_f) is the hole AFTER absorption; the absorbing hole is the progenitor (M_i, chi_i) with
M_i + dM = M_f, J_i + dJ = J_f (echo_common.progenitor).  The reflection is always evaluated on the remnant, so the normalisation changes only the packet amplitude
and the layer (k_c).  With the net normalisation a progenitor exists only if the packet can deliver a positive net energy and still leave the hole at chi_f; the
script finds the largest net energy eps_max E_RD for which one exists and evaluates the echo there (and at eps = 1 if that is allowed).

Noise: (i) the projected O4 curve of the paper (aLIGO_O4_high) in both detectors; (ii) the Hanford and Livingston PSDs measured on 1024 s of GWOSC O4a strain
around GW231123 (psd_H1_GW231123.txt, psd_L1_GW231123.txt).  All SNRs are network values: both detectors at their actual positions and orientations, quadrature
sum, face-on source at the sky position that maximises the network response (echo_common.hl_network, hl_combine).  Zero-phase raised-cosine escape filter,
Boltzmann surface; single reflection (survivor) and re-formed surface (N -> inf, median/min/max over the surface phase).
'scaled' = (network echo SNR)/(network IMR SNR) x observed network SNR of the event.

Cases
  gross (paper default)                 run GW231123: reflection on the remnant, progenitor and k_c of the gross normalisation
  gross, hole before absorption         run IG: everything on the progenitor (bracket of Sec. III)
  net, largest consistent net energy    run GW231123 spectra, amplitude and k_c of the net-normalised packet with eps = eps_max
  net, eps = 1                          only if a progenitor exists
Usage (from code/): python net_normalisation_gw231123.py [--psd-dir DIR] [--rho-obs 20.7] [--out FILE]"""
import os, sys, json, argparse, warnings; warnings.filterwarnings('ignore')
import numpy as np
from scipy.interpolate import CubicSpline
ap = argparse.ArgumentParser(); ap.add_argument('--code', default='.'); ap.add_argument('--runs', default='../runs'); ap.add_argument('--psd-dir', default='net_normalisation'); ap.add_argument('--rho-obs', type=float, default=20.7)
ap.add_argument('--out', default='net_normalisation/net_normalisation_gw231123.json'); A = ap.parse_args()
sys.path.insert(0, os.path.abspath(A.code)); import echo_common as ec
from pycbc.waveform import get_td_waveform
MS = 4.925491025543576e-06
KP, KM = 'H-L network, projected O4', 'H-L network, noise measured at the event'
P1 = {'P': ec.ground_psd('aLIGO_O4_high_asd.txt', 10.3, here=os.path.abspath(A.code))}          # single-interferometer curves (inputs of the network sums only)
for det in ('H1', 'L1'): d_ = np.loadtxt(os.path.join(A.psd_dir, f'psd_{det}_GW231123.txt')); P1[det] = (d_[:, 0], d_[:, 1]**2)
NET = ec.hl_network()
def load(run):
    d = np.load(f'{run}/echo_spectra.npz'); prm = json.load(open(f'{run}/params_for_backreaction.json')); P = json.load(open(f'{run}/params.json')); return d, prm, P
def case(run, amp=1.0, kc=None):
    """amp: packet amplitude relative to the run; kc: escape half-width [1/M of the run] (None: mapping stored in the run)"""
    d, prm, P = load(run); z = P.get('redshift', 0.0); SRC = P['source']; wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; sq = d['sqrt_fin_over_fout']
    Mf, chif, rs0, rs_p, TH = prm['M_f_Msun'], prm['chi_f'], prm['rstar_wall_M'], prm['rstar_ref_M'], prm['T_H_over_Minv']; mOm = float(wf[0] - kf[0])
    a_in0 = d['A_trans']*d['incident_psi4_spectrum_rstar_m20']*np.exp(1j*kf*rs_p); W0 = d['R_wall']*np.exp(-2j*kf*rs0)*sq; j0 = np.argmin(np.abs(kf - 0.02))
    scaleE = (d['echo_psi4_spectrum_equalE']*(1 - R_in*W0)/(T*W0*a_in0))[j0].real
    br = ec.backreaction_net(prm, Mf, chif, P['E_RD_phys_Msun']/Mf, prm['J_over_E_spectral'], 1.0, M_wall_msun=ec.wall_mass(Mf, z))
    if kc is not None: br = dict(br, kc=kc, Lstar=np.pi/kc)
    kc = br['kc']; rsw = ec.wall_rstar(Mf, chif, ec.wall_mass(Mf, z)); k_ = np.arange(-1.31*kc, 1.31*kc, 1e-7); w_ = mOm + k_
    cs = lambda v: (lambda x, a=CubicSpline(wf, v.real), b=CubicSpline(wf, v.imag): a(x) + 1j*b(x))
    Tg, Rs, ag, sg = cs(T)(w_), cs(R_in*sq)(w_), cs(a_in0)(w_), CubicSpline(wf, sq)(w_); S = ec.window(k_, kc, 'raised-cosine'); Ms = Mf*MS
    def H(phi0=0.0, N=0):
        W = np.exp(-np.abs(k_)/(2*TH))*np.exp(1j*phi0)*np.exp(-2j*k_*rsw); h = Tg*W*sg*ag*scaleE*amp*S*(-2/w_**2); return h/(1 - Rs*W) if N == -1 else h
    hp, hc = get_td_waveform(approximant='IMRPhenomT', mass1=SRC[0]*(1 + z), mass2=SRC[1]*(1 + z), spin1z=SRC[2], spin2z=SRC[3], distance=SRC[4], inclination=0.0, coa_phase=0.0, delta_t=1/8192, f_lower=P.get('f_lower', 20.0))
    hpk = float(np.abs(hp.numpy() - 1j*hc.numpy()).max()); x = hp.copy(); x.resize(int(2**np.ceil(np.log2(len(x)))*4)); ff = np.fft.rfftfreq(len(x), d=x.delta_t); X = np.fft.rfft(x.numpy())*x.delta_t
    f = w_/(2*np.pi*Ms); phis = np.linspace(0, 2*np.pi, 72, endpoint=False); Hs = H(); Hr = [H(ph, -1) for ph in phis]
    # time-domain peak of the survivor relative to the merger peak
    uu = np.arange(-2*rsw - 1500, -2*rsw + 1500, 2.0); dk = k_[1] - k_[0]; env = np.abs(np.array([np.sum(Hs*np.exp(-1j*k_*u)) for u in uu]))*dk/(2*np.pi)
    out = dict(run=os.path.basename(run), M_det=Mf, chi=chif, mOmH=mOm, f_thr_Hz=mOm/(2*np.pi*Ms), kc=kc, f_c_Hz=kc/(2*np.pi*Ms), Lstar=br['Lstar'], scaleE_run=float(scaleE), amp_factor=float(amp), survivor_peak_over_merger=float(env.max()), dt_echo_s=float(-2*rsw*Ms), psd={})
    one = {}
    for nm, (fP, SP) in P1.items():      # optimal single-interferometer SNRs: intermediate quantities, not stored
        ok = (f > fP[0]) & (f < fP[-1]); e = lambda h: float(np.sqrt(np.trapezoid((hpk*Ms*np.abs(h[ok]))**2/np.interp(f[ok], fP, SP), f[ok])))
        oki = (ff >= max(fP[0], 10.0)) & (ff <= fP[-1]); one[nm] = (float(np.sqrt(4*np.trapezoid(np.abs(X[oki])**2/np.interp(ff[oki], fP, SP), ff[oki]))), e(Hs), np.array([e(h) for h in Hr]))
    for key, (imr, s, v) in ((KP, tuple(NET['W_opt']*np.asarray(x) for x in one['P'])), (KM, tuple(ec.hl_combine(a_, b_) for a_, b_ in zip(one['H1'], one['L1'])))):
        imr, s = float(imr), float(s)
        out['psd'][key] = dict(IMR=imr, survivor=s, reformed_median=float(np.median(v)), reformed_min=float(v.min()), reformed_max=float(v.max()), survivor_over_IMR=s/imr, reformed_over_IMR=float(np.median(v))/imr,
                               scaled_survivor=s/imr*A.rho_obs, scaled_reformed=float(np.median(v))/imr*A.rho_obs, scaled_reformed_range=[float(v.min())/imr*A.rho_obs, float(v.max())/imr*A.rho_obs])
    return out
R = A.runs; d0, prm0, P0 = load(f'{R}/GW231123'); blk = prm0['pre_absorption_mapping']; assert blk.get('settled_is_remnant'), 'run GW231123 must be a settled-remnant run'
w0 = d0['omega']; I2 = np.abs(d0['incident_psi4_spectrum_rstar_m20'])**2; Mf0, chif0, z0 = P0['Mf'], P0['chif'], P0.get('redshift', 0.0); E0 = P0['E_RD_phys_Msun']/Mf0
def prog_net(eps):
    try: return ec.progenitor(w0, I2, chif0, E0, eps_E=eps, normalisation='net')
    except ValueError: return None
def has(eps): pg = prog_net(eps); return pg is not None and abs(pg['eps_E'] - eps) < 1e-9
def describe(pg):
    b = ec.settled_block(pg, Mf0, chif0, E0, z0); g = pg['eps_E']*E0/pg['net_frac'] if pg['normalisation'] == 'net' else pg['eps_E']*E0
    return dict(chi_i=pg['chi_i'], M_i_over_M_f=pg['M_i'], net_over_gross=pg['net_frac'], eps=pg['eps_E'], n_roots=pg['n_roots'], kc=b['kc_pre_units']*b['ratio'], Lstar=b['Lstar_pre_units']/b['ratio'], amp_factor=pg['amp_factor'],
                gross_flux_over_Mf=g, absorbed_over_Mf=g*(1 + pg['net_frac'])/2, extracted_over_Mf=g*(1 - pg['net_frac'])/2, mOmH_i=pg['mOmH_i'])
OUT = dict(rho_obs=A.rho_obs, network=dict(W_opt=NET['W_opt'], W2_opt=NET['W2_opt'], definition='Hanford-Livingston network, quadrature sum, face-on source at the best sky position'),
           net_over_gross_on_remnant=blk['net_over_gross_on_remnant'], gross=dict(chi_i=blk['chi_pre'], M_i_over_M_f=1/blk['ratio'], net_over_gross=blk['net_over_gross_pre'], eps=blk['eps_E_cap'], kc=blk['kc_pre_units']*blk['ratio'],
           Lstar=blk['Lstar_pre_units']/blk['ratio'], amp_factor=blk['amp_factor'], gross_flux_over_Mf=blk['eps_E_cap']*E0), cases={})
OUT['cases']['gross (paper default)'] = case(f'{R}/GW231123')
if os.path.exists(f'{R}/IG/echo_spectra.npz'): OUT['cases']['gross, hole before absorption (bracket)'] = case(f'{R}/IG')
one = has(1.0); OUT['net_eps1_has_progenitor'] = bool(one)
if one: eps_max = 1.0
else:
    lo, hi = 1e-4, 1.0; assert has(lo), 'no progenitor even for a vanishing net energy'
    while hi - lo > 1e-5:
        mid = 0.5*(lo + hi); lo, hi = (mid, hi) if has(mid) else (lo, mid)
    eps_max = lo
pn = prog_net(eps_max); OUT['net'] = dict(describe(pn), eps_max=eps_max); a_net = pn['amp_factor']/blk['amp_factor']; OUT['net']['amp_over_gross_default'] = a_net
OUT['cases']['net, largest consistent net energy' if not one else 'net, eps = 1'] = case(f'{R}/GW231123', amp=a_net, kc=OUT['net']['kc'])
OUT['net_scan'] = [dict(eps=e, **{k: v for k, v in describe(prog_net(e)).items() if k in ('chi_i', 'net_over_gross', 'kc', 'amp_factor', 'gross_flux_over_Mf')}) for e in np.round(np.linspace(0.1, 1.0, 10)*eps_max, 6)]
json.dump(OUT, open(A.out, 'w'), indent=1)
import csv
with open(A.out.replace('.json', '.csv'), 'w', newline='') as fh:
    rows = [dict(case=nm, chi=round(c['chi'], 4), f_thr_Hz=round(c['f_thr_Hz'], 2), amp_factor=round(c['amp_factor'], 3), noise=p, IMR_network=round(v['IMR'], 2), survivor_network=round(v['survivor'], 4), reformed_network_median=round(v['reformed_median'], 4),
                 reformed_network_min=round(v['reformed_min'], 4), reformed_network_max=round(v['reformed_max'], 4), survivor_scaled=round(v['scaled_survivor'], 4), reformed_scaled=round(v['scaled_reformed'], 4)) for nm, c in OUT['cases'].items() for p, v in c['psd'].items()]
    w_ = csv.DictWriter(fh, fieldnames=list(rows[0])); w_.writeheader(); w_.writerows(rows)
print(f"net/gross on the remnant {OUT['net_over_gross_on_remnant']:.4f}; gross-normalised progenitor chi_i {OUT['gross']['chi_i']:.4f}; net normalisation: eps = 1 allowed: {OUT['net_eps1_has_progenitor']}, eps_max = {OUT['net']['eps_max']:.4f}, chi_i {OUT['net']['chi_i']:.4f}, net/gross on it {OUT['net']['net_over_gross']:.4f}, gross flux {100*OUT['net']['gross_flux_over_Mf']:.1f}% of M_f, amplitude x {OUT['net']['amp_over_gross_default']:.3f} of the default, k_c {OUT['net']['kc']:.5f} (default {OUT['gross']['kc']:.5f})")
for nm, c in OUT['cases'].items():
    print(f"{nm}: chi {c['chi']:.3f}, f_thr {c['f_thr_Hz']:.1f} Hz, f_c {c['f_c_Hz']:.2f} Hz, amp x{c['amp_factor']:.3f}, survivor peak {c['survivor_peak_over_merger']:.2e} of merger")
    for p, v in c['psd'].items(): print(f"    {p:44s} IMR {v['IMR']:6.1f} | survivor {v['survivor']:.3f} re-formed {v['reformed_median']:.3f} [{v['reformed_min']:.3f}, {v['reformed_max']:.3f}] | echo/IMR {100*v['survivor_over_IMR']:.2f}% / {100*v['reformed_over_IMR']:.2f}% | scaled to {A.rho_obs}: {v['scaled_survivor']:.3f} / {v['scaled_reformed']:.3f}")
