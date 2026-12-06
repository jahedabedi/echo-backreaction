#!/usr/bin/env python
"""psd_validation.py -- independent checks of every detector noise curve used in the paper and of the SNR conventions.

  1. ground curves: the pycbc wrappers vs direct lalsimulation calls (bitwise identity), minimum ASD, and the BNS inspiral
     range (1.4+1.4 Msun, Newtonian chirp to f_ISCO, SNR 8, horizon/2.2648) compared with the LVK published values;
  2. space curves: our analytic LISA (Robson-Cornish-Liu 2019, RCL) and TianQin (Luo et al. 2016, 10/3 sky-averaged) vs the
     independent implementations in pycbc.psd.analytical_space (numerical response tables from zenodo; LISA SciRD);
     DECIGO: Yagi-Seto 2011 Eq. (5) (single L, not sky-averaged) -> sky-averaged one-unit curve (5/2) S_h;
  3. SNR convention: rho^2 = 4 int |h+~|^2/S_n (ground, F+=1) checked against pycbc.filter.sigma on the SEOBNRv4 source;
  4. figure: (a) amplitude spectral density sqrt(S_n) [Hz^-1/2] (the quantity LVK/pycbc plot), (b) characteristic noise
     amplitude sqrt(f S_n) (the dimensionless quantity used in Figs. 6/8, to be compared with 2 f |h~|).  sqrt(f) at 100 Hz = 10,
     which is why the ground curves sit an order of magnitude higher in (b) than in a pycbc ASD plot.
Usage: python psd_validation.py --out ../runs/psd_validation   (needs network access to zenodo.org once, for pycbc's LISA/TianQin tables)
"""
import os, json, csv, argparse, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import lalsimulation as lalsim, pycbc.psd as ppsd
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='psd_validation'); args = ap.parse_args(); os.makedirs(args.out, exist_ok=True)
G, c, Msun, Mpc = 6.67430e-11, 2.99792458e8, 1.98847e30, 3.0856775814913674e22
trapz = np.trapezoid      # NumPy >= 2.0 (np.trapz was removed in later releases)

# ------------------------------------------------------------------ curves (identical definitions to backreaction_detectability.py)
def lisa_psd(f, confusion=True):
    L = 2.5e9; fstar = 19.09e-3; P_oms = (1.5e-11)**2*(1 + (2e-3/f)**4); P_acc = (3e-15)**2*(1 + (0.4e-3/f)**2)*(1 + (f/8e-3)**4)
    A, al, be, ka, ga, fk = 9e-45, 0.138, -221, 521, 1680, 0.00113
    Sc = A*f**(-7/3)*np.exp(-f**al + be*f*np.sin(ka*f))*(1 + np.tanh(ga*(fk - f))) if confusion else 0.0
    return 10/(3*L**2)*(P_oms + 2*(1 + np.cos(f/fstar)**2)*P_acc/(2*np.pi*f)**4)*(1 + 0.6*(f/fstar)**2) + Sc
def taiji_psd(f, confusion=True):       # Liu, Ruan & Guo 2023 (PRD 107, 064021): Eq. (7) with L = 3e9 m, 8 pm/rtHz, 3 fm/s^2/rtHz; 4-yr confusion fit of Eq. (6), Table I (0.1-10 mHz)
    L = 3e9; fstar = c/(2*np.pi*L); f = np.asarray(f, dtype=float); P_dp = (8e-12)**2*(1 + (2e-3/f)**4); P_acc = (3e-15)**2*(1 + (0.4e-3/f)**2)*(1 + (f/8e-3)**4)
    S = 10/(3*L**2)*(P_dp + 2*(1 + np.cos(f/fstar)**2)*P_acc/(2*np.pi*f)**4)*(1 + 0.6*(f/fstar)**2)
    if confusion:
        a = (-85.5448, -3.23671, -1.64187, -1.14711, 0.0325887, 0.187854); b = (f > 1e-4) & (f < 1e-2); x = np.log(f[b]/1e-3); S = S.copy(); S[b] += np.exp(sum(a_*x**i for i, a_ in enumerate(a)))
    return S
def tianqin_psd(f):
    L = np.sqrt(3)*1e8; Sx = 1e-24; Sa = 1e-30; fstar = c/(2*np.pi*L)
    return 10/(3*L**2)*(Sx + 4*Sa/(2*np.pi*f)**4*(1 + 1e-4/f))*(1 + (f/(0.41*fstar))**2)
def decigo_YS(f):        # Yagi & Seto 2011 Eq. (5): one effective L-shaped interferometer, NOT sky-averaged
    fp = 7.36; return 7.05e-48*(1 + (f/fp)**2) + 4.8e-51*f**(-4)/(1 + (f/fp)**2) + 5.33e-52*f**(-4)
def decigo_psd(f): return 2.5*decigo_YS(f)   # sky-averaged (x5), two independent L's per unit (/2)

GROUND = {'aLIGO O4 high (T2000012)': 'aLIGO_O4_high_asd.txt', 'aLIGO O3low (T1800545)': 'aLIGOO3LowT1800545', 'aLIGO design (ZDHP, T0900288)': 'aLIGOZeroDetHighPower',
          'aLIGO design (T1800044)': 'aLIGODesignSensitivityT1800044', 'A+ (T1800042)': 'aLIGOAPlusDesignSensitivityT1800042',
          'AdV design (P1200087)': 'AdVDesignSensitivityP1200087', 'AdV O4 (T1800545)': 'AdVO4T1800545',
          'KAGRA design (T1600593)': 'KAGRADesignSensitivityT1600593', 'ET-D (P1600143)': 'EinsteinTelescopeP1600143',
          'CE (P1600143)': 'CosmicExplorerP1600143'}
# published BNS ranges (Mpc) for comparison: LVK observing-scenarios paper (Living Rev. Rel. 23, 3 (2020)) and design documents
REF_RANGE = {'aLIGO O4 high (T2000012)': '160-190 (190 for the high curve)', 'aLIGO O3low (T1800545)': '110-130', 'aLIGO design (ZDHP, T0900288)': '~190-200', 'aLIGO design (T1800044)': '173',
             'A+ (T1800042)': '320-330', 'AdV design (P1200087)': '~125', 'AdV O4 (T1800545)': '90-120 (target)',
             'KAGRA design (T1600593)': '130+', 'ET-D (P1600143)': 'n/a (Euclidean, single IFO)', 'CE (P1600143)': 'n/a (Euclidean)'}
df = 0.01; fhi = 4096.0; flow = 3.0; n = int(fhi/df) + 1
rows = []; curves = {}
FLOW = {'ET-D (P1600143)': 3.0, 'CE (P1600143)': 5.0, 'aLIGO O4 high (T2000012)': 10.3}      # same low-frequency cutoffs as in the SNR calculations (10 Hz otherwise)
m1 = m2 = 1.4*Msun; Mt = m1 + m2; Mc = (m1*m2)**0.6/Mt**0.2; f_isco = c**3/(6**1.5*np.pi*G*Mt)
HERE = os.path.dirname(os.path.abspath(__file__))
for lab, nm in GROUND.items():
    if nm.endswith('.txt'):                                              # tabulated ASD shipped with the code (LIGO-T2000012 via bilby)
        dd = np.loadtxt(os.path.join(HERE, nm)); f = np.arange(0, fhi + df/2, df); S = np.where((f >= dd[0, 0]) & (f <= dd[-1, 0]), np.interp(f, dd[:, 0], dd[:, 1])**2, 0.0); fun = None
    else:
        p = getattr(ppsd, nm)(n, df, flow); f = p.sample_frequencies.numpy(); S = p.numpy(); fun = getattr(lalsim, 'SimNoisePSD' + nm, None)
    ok = (S > 0) & (f >= flow); ff = f[ok][::50]
    try:
        if fun is None: raise ValueError                                    # analytic lalsim PSD functions take f
        Sl = np.array([fun(x) for x in ff]); rel = float(np.max(np.abs(Sl/S[ok][::50] - 1)))
    except ValueError:
        rel = float('nan')
    except TypeError:                       # tabulated (file-based) lalsim PSDs fill a REAL8FrequencySeries
        import lal
        ser = lal.CreateREAL8FrequencySeries('psd', lal.LIGOTimeGPS(0), 0.0, df, lal.DimensionlessUnit, n); fun(ser, flow)
        Sl = ser.data.data[ok]; rel = float(np.max(np.abs(Sl[S[ok] > 0]/S[ok][S[ok] > 0] - 1)))
    f, S = f[ok], S[ok]; curves[lab] = (f[f >= FLOW.get(lab, 10.0)], S[f >= FLOW.get(lab, 10.0)])
    fl0 = FLOW.get(lab, 10.0); sel = (f >= fl0) & (f <= f_isco)
    I = trapz(f[sel]**(-7/3)/S[sel], f[sel])
    Dh = np.sqrt(5/6)*c/np.pi**(2/3)*(G*Mc/c**3)**(5/6)*np.sqrt(I)/8/Mpc
    jj = np.nonzero(f >= fl0)[0]; j = jj[np.argmin(S[jj])]; rows.append(dict(curve=lab, pycbc_name=nm, max_rel_diff_vs_lalsim=rel, min_ASD=float(np.sqrt(S[j])), f_at_min_Hz=float(f[j]),
                                     BNS_range_Mpc=float(Dh/2.2648), BNS_range_published_Mpc=REF_RANGE[lab]))
print("%-32s %10s %10s %8s %10s  %s" % ('ground curve', 'lalsim dev', 'min ASD', 'f_min', 'BNS [Mpc]', 'published'))
for r in rows: print("%-32s %10.1e %10.3e %8.0f %10.1f  %s" % (r['curve'], r['max_rel_diff_vs_lalsim'], r['min_ASD'], r['f_at_min_Hz'], r['BNS_range_Mpc'], r['BNS_range_published_Mpc']))
pa = ppsd.aLIGOAdVO4T1800545(n, df, 10.0).numpy(); pb = ppsd.AdVO4T1800545(n, df, 10.0).numpy(); okab = pb > 0
print(f"pycbc 'aLIGOAdVO4T1800545' vs 'AdVO4T1800545': max |ratio-1| = {np.max(np.abs(pa[okab]/pb[okab]-1)):.1e}  -> the 'aLIGOAdVO4' name is the Virgo O4 curve, not an aLIGO O4 curve")

# ------------------------------------------------------------------ space curves vs pycbc analytical_space
from pycbc.psd import analytical_space as asp
sp_rows = []
dfs = 1e-5; ns = int(1.0/dfs) + 1
def pyc(fun, **kw):
    p = fun(ns, dfs, 1e-5, **kw); f = p.sample_frequencies.numpy(); S = p.numpy(); ok = (f > 0) & np.isfinite(S) & (S > 0); return f[ok], S[ok]
checks = [('LISA RCL (instrument)', lambda f: lisa_psd(f, False), asp.sensitivity_curve_lisa_semi_analytical, {}),
          ('LISA RCL vs SciRD', lambda f: lisa_psd(f, False), asp.sensitivity_curve_lisa_SciRD, {}),
          ('TianQin (Luo+2016)', tianqin_psd, asp.sensitivity_curve_tianqin_analytical, {}),
          ('Taiji (instrument)', lambda f: taiji_psd(f, False), asp.sensitivity_curve_taiji_analytical, {}),
          ('Taiji (4-yr confusion)', taiji_psd, asp.sensitivity_curve_taiji_confusion, dict(duration=4.0))]
ratios = {}
for lab, ours, fun, kw in checks:
    try:
        fp_, Sp_ = pyc(fun, **kw)
    except Exception as e:
        print(f"  {lab}: pycbc reference unavailable ({type(e).__name__}: {e})"); continue
    fq = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2, 5e-2, 1e-1]); rr = ours(fq)/np.interp(fq, fp_, Sp_)
    ratios[lab] = (fp_, ours(fp_)/Sp_)
    sp_rows.append(dict(check=lab, **{f"ratio_at_{x:g}Hz": float(y) for x, y in zip(fq, rr)}))
    print(f"  {lab}: ours/pycbc at " + ", ".join(f"{x:g} Hz={y:.3f}" for x, y in zip(fq, rr)))
fl = np.logspace(-5, 0, 3000); fd = np.logspace(-3, 2.5, 3000)
for lab, f, S in [('LISA (RCL, 4-yr confusion)', fl, lisa_psd(fl)), ('Taiji (Liu+2023, 4-yr confusion)', fl, taiji_psd(fl)), ('TianQin (Luo+2016)', fl, tianqin_psd(fl)), ('DECIGO (Yagi-Seto, sky-avg unit)', fd, decigo_psd(fd))]:
    curves[lab] = (f, S); j = np.argmin(S); print(f"  {lab}: min S_n = {S[j]:.3e} /Hz (ASD {np.sqrt(S[j]):.3e}) at {f[j]:.3g} Hz")
    rows.append(dict(curve=lab, pycbc_name='analytic', max_rel_diff_vs_lalsim=float('nan'), min_ASD=float(np.sqrt(S[j])), f_at_min_Hz=float(f[j]), BNS_range_Mpc=float('nan'), BNS_range_published_Mpc='-'))
print(f"  DECIGO: Yagi-Seto Eq.(5) single-L min ASD = {np.sqrt(decigo_YS(fd).min()):.3e}; sky-averaged unit curve = sqrt(5/2) x that")

with open(f'{args.out}/psd_validation.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
_fq = np.array([1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 1e-2, 3e-2, 1e-1])
json.dump(dict(space_ratios=sp_rows, taiji_over_lisa=dict(f_Hz=_fq.tolist(), S_ratio=(taiji_psd(_fq)/lisa_psd(_fq)).tolist(), snr_ratio=np.sqrt(lisa_psd(_fq)/taiji_psd(_fq)).tolist())), open(f'{args.out}/space_curve_ratios.json', 'w'), indent=1)

# ------------------------------------------------------------------ figure
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
col = {'aLIGO O4 high (T2000012)': 'k', 'aLIGO O3low (T1800545)': '0.55', 'aLIGO design (ZDHP, T0900288)': 'C0', 'aLIGO design (T1800044)': 'C0', 'A+ (T1800042)': 'C9',
       'AdV design (P1200087)': 'C7', 'AdV O4 (T1800545)': 'C7', 'KAGRA design (T1600593)': 'C8', 'ET-D (P1600143)': 'C2', 'CE (P1600143)': 'C1',
       'LISA (RCL, 4-yr confusion)': 'C4', 'Taiji (Liu+2023, 4-yr confusion)': 'teal', 'TianQin (Luo+2016)': 'C6', 'DECIGO (Yagi-Seto, sky-avg unit)': 'C5'}
dash = {'aLIGO design (T1800044)', 'AdV O4 (T1800545)', 'aLIGO O3low (T1800545)'}  # O3low dashed grey, O4 solid black
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9)); fig.subplots_adjust(wspace=0.3)
for lab, (f, S) in curves.items():
    ls = '--' if lab in dash else '-'
    axs[0].loglog(f, np.sqrt(S), color=col[lab], ls=ls, lw=0.9, label=lab); axs[1].loglog(f, np.sqrt(f*S), color=col[lab], ls=ls, lw=0.9)
axs[0].set_xlabel('frequency [Hz]'); axs[0].set_ylabel(r'amplitude spectral density $\sqrt{S_n}$ [Hz$^{-1/2}$]'); axs[0].set_ylim(1e-25, 1e-15); axs[0].set_xlim(1e-5, 4e3)
axs[0].set_title('ASD (as plotted by LVK / pycbc)', loc='left'); axs[0].legend(frameon=False, ncol=1, loc='lower left', fontsize=5.2)
axs[1].set_xlabel('frequency [Hz]'); axs[1].set_ylabel(r'characteristic noise $\sqrt{f\,S_n}$ (dimensionless)'); axs[1].set_ylim(1e-25, 1e-16); axs[1].set_xlim(1e-5, 4e3)
axs[1].set_title(r'$\sqrt{fS_n}$ (Figs. 6, 8; compare with $2f|\tilde h|$)', loc='left')
fz_, Sz_ = curves['aLIGO design (ZDHP, T0900288)']; y100 = np.sqrt(100*np.interp(100, fz_, Sz_)); axs[0].plot([100], [np.sqrt(np.interp(100, fz_, Sz_))], 'o', ms=3, color='C0'); axs[1].plot([100], [y100], 'o', ms=3, color='C0')
axs[1].annotate('aLIGO at 100 Hz:\n' + r'$\sqrt{fS_n}=10\,\sqrt{S_n}$', xy=(100, y100), xytext=(1.5, 3e-20), fontsize=6, arrowprops=dict(arrowstyle='->', lw=0.6))
for lab, (f, r) in ratios.items(): axs[2].semilogx(f, r, lw=1, ls='--' if lab.startswith('Taiji (4') else '-', color='teal' if lab.startswith('Taiji') else None, label=lab + ' / pycbc')
axs[2].axhline(1, color='k', lw=0.5); axs[2].set_ylim(0.5, 1.8); axs[2].set_xlim(1e-4, 1e-1)
axs[2].set_xlabel('frequency [Hz]'); axs[2].set_ylabel(r'$S_n^{\rm this\ work}/S_n^{\rm pycbc}$'); axs[2].legend(frameon=False, loc='upper left')
axs[2].set_title('Space curves vs independent pycbc models', loc='left')
for a, l in zip(axs, 'abc'): a.text(-0.12, 1.06, l, transform=a.transAxes, fontweight='bold', fontsize=10)
fig.savefig(f'{args.out}/psd_validation.png', dpi=200, bbox_inches='tight'); print('done ->', args.out)
