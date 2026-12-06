#!/usr/bin/env python
"""
backreaction_detectability.py -- Frequency-dependent backreaction (Guo-Mathur objection) and detectability of the
surviving signal.  Works from the saved transfer functions of the main pipeline (boltzmann_echo_spectra.npz,
boltzmann_echo_params.json) and recomputes, for any remnant mass:
  * energy of the ingoing ringdown packet, enlarged Kerr trapped surface (area-based), trapped-layer thickness L_* in r*,
    escape wavenumber k_c = pi/L_*;
  * the surviving single-pass signal  h_br = S(k) * h_1  (first echo filtered by the confinement window);
  * face-on SNRs: ground interferometers with F+=1 (aLIGO O4 'high' projection LIGO-T2000012 [tabulated ASD shipped with bilby], aLIGO design, A+, AdV, KAGRA, ET-D, CE: rho^2 = 4 int |h+~|^2/S_n),
    space detectors with sky/polarization-averaged S_n (LISA, TianQin, DECIGO: rho^2 = 4 int (|h+~|^2+|hx~|^2)/S_n, RCL 2019 Eq. 4,17),
    compared with the IMR and with the first echo without backreaction.
Run:  python backreaction_detectability.py  [--npz boltzmann_echo_spectra.npz --params boltzmann_echo_params.json]
Outputs in ./out_br : backreaction_detectability.csv, backreaction_detectability.png, backreaction_escape_vs_mass.csv
"""
import os, sys, json, csv, argparse, warnings
import numpy as np
warnings.filterwarnings('ignore')
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
from scipy.integrate import quad
from pycbc.waveform import get_td_waveform
import pycbc.psd as ppsd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument('--npz', default='boltzmann_echo_spectra.npz'); ap.add_argument('--params', default='boltzmann_echo_params.json')
ap.add_argument('--out', default='out_br'); ap.add_argument('--tau0', type=float, default=-4.0); ap.add_argument('--wlen', type=float, default=8.0); args = ap.parse_known_args()[0]; os.makedirs(args.out, exist_ok=True)
MSUN_S = 4.925491025543576e-06; Msun = 1.98847e30; Mpc = 3.0856775814913674e22
G_SI, c_SI, hbar = 6.6743e-11, 2.99792458e8, 1.054571817e-34; M_Pl = np.sqrt(hbar*c_SI/G_SI)

# ---------------------------------------------------------------- saved transfer functions (units M_f = 1)
d = np.load(args.npz); prm = json.load(open(args.params))
wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; Atr = d['A_trans']; sq_fio = d['sqrt_fin_over_fout']
R_B = d['R_wall']; I_in = d['incident_psi4_spectrum_rstar_m20']; S_E = d['echo_psi4_spectrum_equalE']
Mf, chif, rp, OmH, T_H, rs_wall0, rs_p = prm['M_f_Msun'], prm['chi_f'], prm['r_plus'], prm['Omega_H'], prm['T_H_over_Minv'], prm['rstar_wall_M'], prm['rstar_ref_M']
M, a, m = 1.0, chif, 2; rm = M - np.sqrt(M**2 - a**2); dwf = wf[1] - wf[0]
a_in0 = Atr*I_in*np.exp(1j*kf*rs_p)
W0 = R_B*np.exp(-2j*kf*rs_wall0)*sq_fio; j0 = np.argmin(np.abs(wf - 0.5))
scaleE = (S_E*(1 - R_in*W0)/(T*W0*a_in0))[j0].real                    # equal-energy normalisation factor (eps_E = 1)
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import echo_common as _ect; taper = _ect.edge_taper(wf)        # edge tapers at the ends of the stored frequency grid (0.25-0.28 and 0.70-0.75 for the GW150914-like run; the grid follows the threshold with spin)
def rstar_of_r(rv): return rv + 2*M*rp/(rp - rm)*np.log((rv - rp)/(2*M)) - 2*M*rm/(rp - rm)*np.log((rv - rm)/(2*M))
def wall_rstar(M_msun): return -0.5*4*(1 + 1/np.sqrt(1 - chif**2))*np.log(M_msun*Msun/M_Pl)
def first_echo_spec(M_msun, eps_E=1.0):
    W = R_B*np.exp(-2j*kf*wall_rstar(M_msun))*sq_fio
    return T*W*a_in0*scaleE*np.sqrt(eps_E)*taper                      # single pass, psi4 units (dimensionless)
def full_echo_spec(M_msun, eps_E=1.0):
    W = R_B*np.exp(-2j*kf*wall_rstar(M_msun))*sq_fio
    return T*W*a_in0*scaleE*np.sqrt(eps_E)*taper/(1 - R_in*W)

# ---------------------------------------------------------------- ingoing energy (physical) from the IMR ringdown
APPROX = prm.get('approximant', 'SEOBNRv4')                      # written by kerr_echo_pipeline.py (stage 4)
_P = json.load(open(os.path.join(os.path.dirname(args.npz), 'params.json'))); SRC = _P.get('source', [36.0, 29.0, 0.3, -0.1, 410.0]); ZS = _P.get('redshift', 0.0); DREF = SRC[4]
hp, hc = get_td_waveform(approximant=APPROX, mass1=SRC[0]*(1 + ZS), mass2=SRC[1]*(1 + ZS), spin1z=SRC[2], spin2z=SRC[3], distance=DREF,
                         inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=_P.get('f_lower', 20.0))
h = hp.numpy() - 1j*hc.numpy(); t = hp.sample_times.numpy(); ip = np.argmax(np.abs(h)); Mf_s = Mf*MSUN_S; tau = (t - t[ip])/Mf_s
sc = np.abs(h[ip]); hn = h/sc
Y22 = np.sqrt(5/(4*np.pi)); D = DREF*Mpc; hd = np.gradient(h/Y22, t)
tau_last = tau[np.nonzero(np.abs(hn) > 0)[0][-1]]; tau_end = tau_last - 0.5
endt = 0.5 + 0.5*np.cos(np.pi*np.clip((tau - (tau_end - 20.0))/20.0, 0, 1))
win = np.clip((tau - args.tau0)/args.wlen, 0, 1); win = np.where(win <= 0, 0, np.where(win >= 1, 1, 0.5 - 0.5*np.cos(np.pi*win)))*endt*(tau < tau_end)
pref = (c_SI**3/G_SI)*D**2/(16*np.pi)*2/c_SI**2/Msun
E_RD_msun = pref*np.trapezoid(np.abs(hd*win)**2, t); E_RD_frac = E_RD_msun/Mf          # dimensionless (independent of mass rescaling)
wbar = np.sum(wf*np.abs(I_in)**2)/np.sum(np.abs(I_in)**2)
print(f"[window] ramp {args.tau0:+.1f} to {args.tau0+args.wlen:+.1f} M, end taper over the last 20 M of data\nE_RD = {E_RD_msun:.4f} Msun = {E_RD_frac:.3e} M_f ; mean M omega of ingoing packet = {wbar:.4f}")

# ---------------------------------------------------------------- trapped surface and escape wavenumber
import sys as _sys; _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import echo_common as ec
J_over_E = prm.get('J_over_E_spectral', m/wbar)                    # spectral angular-momentum flux int (m/w) dE_H / int dE_H
WINDOW = os.environ.get('ECHO_WINDOW', 'raised-cosine')                # escape-window shape (robustness tests; default of the paper)
def backreaction(M_msun, eps_E=1.0):     # equal-area mapping prescription (echo_common.backreaction): exact BL-sphere area, spectral dJ
    return ec.backreaction_net(prm, M_msun, chif, E_RD_frac, J_over_E, eps_E)
def S_win(k, kc): return ec.window(k, kc, WINDOW)
def survivor_spec(M_msun, eps_E=1.0):
    br = backreaction(M_msun, eps_E); return first_echo_spec(M_msun, eps_E)*S_win(kf, br['kc']), br

# ---------------------------------------------------------------- detector noise curves
def lisa_psd(f):                      # Robson, Cornish & Liu 2019, sky-averaged, 4-yr confusion
    L = 2.5e9; fstar = 19.09e-3; P_oms = (1.5e-11)**2*(1 + (2e-3/f)**4); P_acc = (3e-15)**2*(1 + (0.4e-3/f)**2)*(1 + (f/8e-3)**4)
    A, al, be, ka, ga, fk = 9e-45, 0.138, -221, 521, 1680, 0.00113
    f = np.asarray(f, dtype=float); lo = f < 0.1; Sc = np.zeros_like(f); fc = f[lo]
    Sc[lo] = A*fc**(-7/3)*np.exp(-fc**al + be*fc*np.sin(ka*fc))*(1 + np.tanh(ga*(fk - fc)))   # confusion term: evaluated only where it is non-negligible (overflows above ~3 Hz)
    return 10/(3*L**2)*(P_oms + 2*(1 + np.cos(f/fstar)**2)*P_acc/(2*np.pi*f)**4)*(1 + 0.6*(f/fstar)**2) + Sc
taiji_psd = ec.taiji_psd              # Liu, Ruan & Guo 2023 (PRD 107, 064021): RCL form with the Taiji parameters + their 4-yr confusion fit (echo_common.py)
def tianqin_psd(f):                   # Luo et al. 2016 (CQG 33, 035010) analytic form, sky-averaged factor 10/3
    L = np.sqrt(3)*1e8; Sx = 1e-24; Sa = 1e-30; fstar = c_SI/(2*np.pi*L)
    return 10/(3*L**2)*(Sx + 4*Sa/(2*np.pi*f)**4*(1 + 1e-4/f))*(1 + (f/(0.41*fstar))**2)
def decigo_psd(f):                    # Yagi & Seto 2011 Eq. (5) (PRD 83, 044011) is a NON-sky-averaged single-L PSD (60 deg in noise);
    # sky-averaged single L = 5 S_h (their Sec. II), one unit = two independent L's -> sky-averaged unit PSD = (5/2) S_h (RCL convention)
    fp = 7.36; return 2.5*(7.05e-48*(1 + (f/fp)**2) + 4.8e-51*f**(-4)/(1 + (f/fp)**2) + 5.33e-52*f**(-4))
HERE = os.path.dirname(os.path.abspath(__file__))
def ground_psd(name, flow, fhigh=8192.0, df=0.05):
    if name.endswith('.txt'):                                            # tabulated ASD file (f, sqrt(S_n)) next to this script
        dd = np.loadtxt(os.path.join(HERE, name)); f = np.arange(flow, min(fhigh, dd[-1, 0]), df); S = np.interp(f, dd[:, 0], dd[:, 1])**2; return f, S
    n = int(fhigh/df) + 1; p = getattr(ppsd, name)(n, df, flow); f = p.sample_frequencies.numpy(); S = p.numpy(); ok = (S > 0) & (f >= flow); return f[ok], S[ok]
# NB: pycbc/lalsim 'aLIGOAdVO4T1800545' is the Advanced-Virgo O4 curve (identical to 'AdVO4T1800545'); no aLIGO O4 curve ships with lalsimulation.
# The aLIGO O4 curve used here is the LVK observing-scenario 'O4 high' projection (LIGO-T2000012, BNS range 190 Mpc), file aLIGO_O4_high_asd.txt (from bilby).
DETS = {'aLIGO O4': ('aLIGO_O4_high_asd.txt', 10.3), 'aLIGO design': ('aLIGOZeroDetHighPower', 10.0), 'A+': ('aLIGOAPlusDesignSensitivityT1800042', 10.0),
        'Adv. Virgo': ('AdVDesignSensitivityP1200087', 10.0), 'KAGRA': ('KAGRADesignSensitivityT1600593', 10.0),
        'ET-D': ('EinsteinTelescopeP1600143', 3.0), 'CE': ('CosmicExplorerP1600143', 5.0)}
PSDS = ec.network_psds({nm: ground_psd(pn, fl) for nm, (pn, fl) in DETS.items()})   # LIGO entries: Hanford-Livingston network (effective noise S_n/W^2, echo_common.py)
fl_ = np.logspace(-5, 1, 6000); PSDS['LISA'] = (fl_, lisa_psd(fl_)); PSDS['Taiji'] = (fl_, taiji_psd(fl_)); PSDS['TianQin'] = (fl_, tianqin_psd(fl_))
fd_ = np.logspace(-3, 3, 6000); PSDS['DECIGO'] = (fd_, decigo_psd(fd_))
SPACE = {'LISA', 'Taiji', 'TianQin', 'DECIGO'}
POL_POWER = {nm: (0.5 if nm in SPACE else 0.25) for nm in PSDS}   # |h+~|^2 = |H|^2/4 (ground, F+=1);  |h+~|^2+|hx~|^2 = |H|^2/2 (space, sky-averaged S_n)

# ---------------------------------------------------------------- SNR machinery (template rescaled in mass; h ∝ M, t ∝ M)
du_M = (t[1] - t[0])/Mf_s; n_imr = int(2**np.ceil(np.log2(len(hn)*4)))
w_imr = -2*np.pi*np.fft.fftfreq(n_imr, d=du_M); H_imr = np.fft.fft(hn, n_imr)*du_M; oi = np.argsort(w_imr); w_imr = w_imr[oi]; H_imr = H_imr[oi]
def snr_of(Hw, wg, M_msun, D_Mpc, f_psd, S_psd, pol_power):
    Ms = M_msun*MSUN_S; Aamp = sc*(M_msun/Mf)*(DREF/D_Mpc); f = wg/(2*np.pi*Ms); ok = (f > f_psd[0]) & (f < f_psd[-1]) & (wg > 0)
    Sn = np.interp(f[ok], f_psd, S_psd); hf = Aamp*Ms*np.abs(Hw[ok]); return np.sqrt(4*pol_power*np.trapezoid(hf**2/Sn, f[ok]))
masses_ground = np.array([10, 20, 30, 45, 67, 90, 130, 200, 300, 500, 800, 1200, 2000, 3000])
masses_space = np.array([1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8])
rows = []
for nm, (fp_, Sp_) in PSDS.items():
    space = nm in SPACE; ms = masses_space if space else masses_ground; Dd = 3000.0 if space else 410.0
    if nm == 'DECIGO': ms = np.array([30, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6])
    for Mm in ms:
        Hbr, br = survivor_spec(Mm); H1 = first_echo_spec(Mm)/(-wf**2/2); Hbr = Hbr/(-wf**2/2); Hfull = full_echo_spec(Mm)/(-wf**2/2)
        pp = POL_POWER[nm]; s_imr = snr_of(H_imr, w_imr, Mm, Dd, fp_, Sp_, pp); s_e1 = snr_of(H1, wf, Mm, Dd, fp_, Sp_, pp); s_full = snr_of(Hfull, wf, Mm, Dd, fp_, Sp_, pp); s_br = snr_of(Hbr, wf, Mm, Dd, fp_, Sp_, pp)
        rows.append(dict(detector=nm, M_msun=Mm, D_Mpc=Dd, snr_imr=s_imr, snr_echo_train_noBR=s_full, snr_first_echo_noBR=s_e1, snr_survivor_BR=s_br,
                         ratio_survivor_to_imr=s_br/s_imr if s_imr > 0 else np.nan, ratio_survivor_to_first_echo=s_br/s_e1 if s_e1 > 0 else np.nan,
                         D_survivor_snr8_Mpc=Dd*s_br/8, k_c_per_M=br['kc'], f_c_Hz=br['kc']/(2*np.pi*Mm*MSUN_S), L_star_M=br['Lstar'], f_H_Hz=m*OmH/(2*np.pi*Mm*MSUN_S)))
with open(f'{args.out}/backreaction_detectability.csv', 'w', newline='') as f:
    wcsv = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wcsv.writeheader(); [wcsv.writerow(r) for r in rows]
print("\nSurvivor SNR (eps_E=1), ground detectors @410 Mpc:")
for Mm in [30, 67, 130, 300, 800, 2000]:
    print(f"  M={Mm:5d}: " + "  ".join(f"{nm}={next(r['snr_survivor_BR'] for r in rows if r['detector']==nm and r['M_msun']==Mm):.3f}" for nm in DETS))
print("Survivor SNR, space detectors @3 Gpc:")
for nm in SPACE:
    rr = [r for r in rows if r['detector'] == nm]; print(f"  {nm}: " + ", ".join(f"M={r['M_msun']:.0e}:{r['snr_survivor_BR']:.2f}" for r in rr))
print("Survivor/first-echo SNR ratio range:", min(r['ratio_survivor_to_first_echo'] for r in rows if np.isfinite(r['ratio_survivor_to_first_echo'])), max(r['ratio_survivor_to_first_echo'] for r in rows if np.isfinite(r['ratio_survivor_to_first_echo'])))

# ---------------------------------------------------------------- figure
cols = {'aLIGO O4': 'k', 'aLIGO design': 'C0', 'A+': 'C9', 'Adv. Virgo': 'C7', 'KAGRA': 'C8', 'ET-D': 'C2', 'CE': 'C1', 'LISA': 'C4', 'Taiji': 'teal', 'TianQin': 'C6', 'DECIGO': 'C5'}
fig = plt.figure(figsize=(13, 4)); gs = fig.add_gridspec(1, 3, wspace=0.35)
ax = fig.add_subplot(gs[0, 0])
for nm, (fp_, Sp_) in PSDS.items(): ax.loglog(fp_, np.sqrt(fp_*Sp_), color=cols[nm], lw=1, ls='--' if nm == 'aLIGO O4' else '-')
def hchar(Hw, wg, Mm, Dd, pol_power):   # 2 f |h+~| (ground, vs sqrt(f S_n)) or 2 f (|h+~|^2+|hx~|^2)^(1/2) (space, RCL Eq. 29)
    Ms = Mm*MSUN_S; A_ = sc*(Mm/Mf)*(DREF/Dd); f = wg/(2*np.pi*Ms); ok = wg > 0.02; return f[ok], 2*f[ok]*A_*Ms*np.abs(Hw[ok])*np.sqrt(pol_power)
for Mm, Dd, ls, pp in [(67, 410, '-', 0.25), (1e6, 3000, '--', 0.5)]:
    f1, h1 = hchar(H_imr, w_imr, Mm, Dd, pp); ax.loglog(f1, h1, color='0.25', lw=1.1, ls=ls)
    Hb, _ = survivor_spec(Mm); f2, h2 = hchar(Hb/(-wf**2/2), wf, Mm, Dd, pp); ax.loglog(f2, h2, color='C3', lw=1.3, ls=ls)
ax.plot([], [], color='0.25', label='IMR: 67 $M_\\odot$@410 Mpc (solid),\n$10^6M_\\odot$@3 Gpc (dashed)'); ax.plot([], [], color='C3', label='backreaction survivor')
ax.set_xlim(1e-4, 4e3); ax.set_ylim(1e-25, 1e-16); ax.set_xlabel('frequency [Hz]'); ax.set_ylabel('characteristic strain $h_c$, noise $\\sqrt{fS_n}$'); ax.legend(frameon=False, fontsize=6, loc='upper right')
ax.set_title('Survivor: a $\\pm4$ Hz line at $m\\Omega_H/2\\pi$', loc='left')
ax = fig.add_subplot(gs[0, 1])
for nm in PSDS:
    rr = [r for r in rows if r['detector'] == nm]; ax.loglog([r['M_msun'] for r in rr], [max(r['snr_survivor_BR'], 1e-6) for r in rr], 'o-', color=cols[nm], ms=3, lw=1, label=nm)
ax.axhline(8, color='0.5', ls=':', lw=0.8); ax.set_xlabel('remnant mass $M_f$ [$M_\\odot$]'); ax.set_ylabel('face-on SNR of surviving signal ($\\epsilon_E=1$)'); ax.legend(frameon=False, fontsize=6, ncol=2, loc='lower right'); ax.set_ylim(1e-4, 1e3)
ax.set_title('Ground @410 Mpc, space @3 Gpc', loc='left')
ax = fig.add_subplot(gs[0, 2])
for nm in PSDS:
    rr = [r for r in rows if r['detector'] == nm]; ax.semilogx([r['M_msun'] for r in rr], [100*r['ratio_survivor_to_first_echo'] for r in rr], 'o-', color=cols[nm], ms=3, lw=1, label=nm)
ax.set_xlabel('remnant mass $M_f$ [$M_\\odot$]'); ax.set_ylabel('SNR$_{\\rm survivor}$ / SNR$_{\\rm first\\ echo,\\,no\\ BR}$ [%]'); ax.set_title('Survivor-to-first-echo SNR ratio', loc='left')
for a_ in fig.axes: a_.margins(0.05)
fig.savefig(f'{args.out}/backreaction_detectability.png', dpi=200, bbox_inches='tight')
with open(f'{args.out}/backreaction_escape_vs_mass.csv', 'w', newline='') as f:
    wcsv = csv.writer(f); wcsv.writerow(['M_msun', 'L_star_M', 'k_c_per_M', 'f_H_Hz', 'f_c_Hz', 'rstar_wall_M'])
    for Mm in np.logspace(1, 8, 29): br = backreaction(Mm); wcsv.writerow([Mm, br['Lstar'], br['kc'], m*OmH/(2*np.pi*Mm*MSUN_S), br['kc']/(2*np.pi*Mm*MSUN_S), br['rs_wall']])
print("done ->", args.out)
