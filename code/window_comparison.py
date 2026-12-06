#!/usr/bin/env python
"""window_comparison.py (v2) -- IMR waveform before/after the ringdown ramp.  The ramp of the NEW window can be placed by its centre
(default: centred on the |h22| peak, tau = 0) or by its start; it is compared with the 10 M-start baseline of kerr_echo_pipeline.py.
The window multiplies psi4 = 0.5 d^2 h22/dtau^2 (what the echo pipeline does); tau is in units of M_f from the |h22| peak.
Usage:  python window_comparison.py [--centre 0.0 | --start 0.0] [--wlen 8.0] [--out window_comparison_centered.png]"""
import os, sys, argparse, numpy as np, warnings; warnings.filterwarnings('ignore')
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
from pycbc.waveform import get_td_waveform
from pycbc import conversions as cv
from scipy.interpolate import CubicSpline
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(); g.add_argument('--centre', type=float, default=0.0); g.add_argument('--start', type=float, default=None)
ap.add_argument('--wlen', type=float, default=8.0); ap.add_argument('--approximant', default='IMRPhenomT'); ap.add_argument('--out', default='window_comparison_centered.png'); args = ap.parse_known_args()[0]
WLEN = args.wlen; TAU0_BASE = 10.0
TAU0_NEW = args.start if args.start is not None else args.centre - WLEN/2          # start of the new ramp
CENTRE_NEW = TAU0_NEW + WLEN/2
MSUN_S = 4.925491025543576e-06; G_SI, c_SI, Msun, Mpc = 6.6743e-11, 2.99792458e8, 1.98847e30, 3.0856775814913674e22
ZS = 0.09; SRC = [36.0*(1 + ZS), 29.0*(1 + ZS), 0.3, -0.1]      # GW150914-like source: source-frame 36 + 29 Msun at z = 0.09; detector-frame masses, as in kerr_echo_pipeline.py
hp, hc = get_td_waveform(approximant=args.approximant, mass1=SRC[0], mass2=SRC[1], spin1z=SRC[2], spin2z=SRC[3], distance=410.0, inclination=0.0, coa_phase=0.0, delta_t=1/16384, f_lower=20.0)
h = hp.numpy() - 1j*hc.numpy(); t = hp.sample_times.numpy(); ip = np.argmax(np.abs(h)); sc = np.abs(h[ip])
Mf = float(cv.final_mass_from_initial(SRC[0], SRC[1], spin1z=0.3, spin2z=-0.1)); Mf_s = Mf*MSUN_S
tau = (t - t[ip])/Mf_s; hn = h/sc; N = len(tau); dtau = tau[1]-tau[0]
cr, ci = CubicSpline(tau, hn.real), CubicSpline(tau, hn.imag)
psi4 = 0.5*(cr(tau, 2) + 1j*ci(tau, 2)); hdot = cr(tau, 1) + 1j*ci(tau, 1)
okm = tau < tau[-1] - 1                                    # upper support limit of F_rd; the window itself is zero before its start
def win(tau0, wlen=None):
    wlen = WLEN if wlen is None else wlen; x = np.clip((tau - tau0)/wlen, 0, 1); return np.where(x <= 0, 0.0, np.where(x >= 1, 1.0, 0.5 - 0.5*np.cos(np.pi*x)))
def energy_Msun(tau0):                                     # l=|m|=2 energy of the windowed hdot, physical units (same formula as Sec. 6b)
    I = np.trapezoid(np.abs(hdot*win(tau0)*okm)**2, tau)
    return (c_SI**3/G_SI)*(410.0*Mpc)**2/(16*np.pi)*2/c_SI**2/Msun*(sc/np.sqrt(5/(4*np.pi)))**2/Mf_s*I
def lowshare(w):                                           # share of 1/omega^2-weighted spectral energy of windowed psi4 below M omega = 0.5 (0.1 < M omega < 1.2)
    n = 2**17; wv = -2*np.pi*np.fft.fftfreq(n, d=dtau); F = np.fft.fft(psi4*w*okm, n)*dtau; b = (wv > 0.1) & (wv < 1.2); l = b & (wv < 0.5)
    return np.sum(np.abs(F[l])**2/wv[l]**2)/np.sum(np.abs(F[b])**2/wv[b]**2)
W_new, W_base = win(TAU0_NEW)*okm, win(TAU0_BASE)*okm
P_new, P_base = psi4*W_new, psi4*W_base
winst = -np.gradient(np.unwrap(np.angle(hn)), tau)
# ------------------------------------------------------------------ diagnostics
j_pk = np.argmax(np.abs(psi4)*((tau > -40) & (tau < 60)))
print(f"new ramp: starts {TAU0_NEW:+.1f} M, centre {CENTRE_NEW:+.1f} M, ends {TAU0_NEW+WLEN:+.1f} M;  baseline ramp: {TAU0_BASE:.0f} to {TAU0_BASE+WLEN:.0f} M")
print(f"window weight at the |h| peak (tau=0): new {np.interp(0, tau, W_new):.2f}, baseline {np.interp(0, tau, W_base):.2f};  at the |psi4| peak (tau={tau[j_pk]:+.1f} M): new {W_new[j_pk]:.2f}, baseline {W_base[j_pk]:.2f}")
for nm, P in [('new', P_new), ('baseline', P_base)]:
    k = np.argmax(np.abs(P)*(tau < 100)); print(f"  {nm}: windowed |psi4| peak = {np.abs(P[k]):.4f} at tau = {tau[k]:+.1f} M = {np.abs(P[k])/np.abs(psi4[j_pk])*100:.0f}% of the unwindowed peak")
pre = (tau > -8) & (tau < 0); kp = np.argmax(np.abs(psi4.real)*pre)
print(f"pre-peak lobe of Re psi4: extremum {psi4.real[kp]:+.4f} at tau = {tau[kp]:+.1f} M, kept with weight {W_new[kp]:.2f} (new) / {W_base[kp]:.2f} (alternative) -> {P_new.real[kp]:+.4f} after window")
print("instantaneous M*omega of h22 at ramp start / centre / end of the new window:", [f"{winst[np.argmin(np.abs(tau-x))]:.3f}" for x in (TAU0_NEW, CENTRE_NEW, TAU0_NEW+WLEN)], "(Kerr 220: 0.545)")
rows = [('baseline (ramp starts at 10 M)', TAU0_BASE), ('previous test (ramp starts at 0 M)', 0.0), (f'new (ramp centred at {CENTRE_NEW:+.0f} M)', TAU0_NEW)]
E10 = energy_Msun(TAU0_BASE)
print(f"{'window':38s} {'E_RD [Msun]':>12s} {'% of M_f':>9s} {'E/E_base':>9s} {'share Mw<0.5':>13s}")
for nm, t0 in rows: E = energy_Msun(t0); print(f"{nm:38s} {E:12.3f} {E/Mf*100:9.2f} {E/E10:9.2f} {lowshare(win(t0)):13.3f}")
# ------------------------------------------------------------------ figure
try: apply_figure_style(sizes=(9, 8, 7))
except NameError: pass
lab_new = f'ramp centred at {CENTRE_NEW:g} $M_f$' if args.start is None else f'ramp starts at {TAU0_NEW:g} $M_f$'
fig = plt.figure(figsize=(11.5, 7.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.42, wspace=0.28)
ax = fig.add_subplot(gs[0, :]); sel = (tau > -150) & (tau < 110)
ax.plot(tau[sel], hn.real[sel], color='0.25', lw=0.9, label='$h_+$ (IMR, before time window)'); ax.plot(tau[sel], -hn.imag[sel], color='0.65', lw=0.9, label='$h_\\times$')
ax.set_xlabel('time since merger peak $\\tau$ [$M_f$]'); ax.set_ylabel('IMR strain / $|h|_{\\rm peak}$'); ax.set_xlim(-150, 110); ax.set_ylim(-1.15, 1.15)
a2 = ax.twinx(); a2.plot(tau[sel], W_new[sel], color='C3', lw=1.6, label='time window, ' + lab_new); a2.plot(tau[sel], W_base[sel], color='C0', lw=1.2, ls='--', label='time window, ramp starts at 10 $M_f$ (alternative)')
a2.set_ylabel('time-window weight'); a2.set_ylim(-0.05, 1.25); a2.spines['right'].set_visible(True)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); ax.legend(h1+h2, l1+l2, frameon=False, loc='upper left', fontsize=7, ncol=2)
ax.set_title('Ramp centred on the strain peak: half weight at $\\tau=0$, full weight from +4 $M_f$', loc='left')
try: panel_letter(ax, 'a')
except NameError: pass
sel2 = (tau > -30) & (tau < 100)
ax = fig.add_subplot(gs[1, 0])
ax.plot(tau[sel2], psi4.real[sel2], color='0.78', lw=3.0, zorder=1, label='before time window')
ax.plot(tau[sel2], P_base.real[sel2], color='C0', lw=1.0, ls='--', label='after, ramp starts at 10 $M_f$')
ax.plot(tau[sel2], P_new.real[sel2], color='C3', lw=1.2, label='after, ' + lab_new)
ax.axvline(0, color='0.8', lw=0.8, zorder=0); ax.set_xlabel('time since merger peak $\\tau$ [$M_f$]'); ax.set_ylabel('Re $\\psi_4$ [$|h|_{\\rm peak}/M_f^2$]'); ax.legend(frameon=False, fontsize=7, loc='upper right')
ax.set_title('Re $\\psi_4$: centred ramp keeps the first post-peak lobe', loc='left')
try: panel_letter(ax, 'b')
except NameError: pass
sel3 = (tau > -30) & (tau < 300); ax = fig.add_subplot(gs[1, 1]); eps = 1e-12
ax.semilogy(tau[sel3], np.abs(psi4[sel3]) + eps, color='0.78', lw=3.0, zorder=1, label='before time window')
ax.semilogy(tau[sel3], np.abs(P_base[sel3]) + eps, color='C0', lw=1.0, ls='--', label='after, ramp starts at 10 $M_f$')
ax.semilogy(tau[sel3], np.abs(P_new[sel3]) + eps, color='C3', lw=1.2, label='after, ' + lab_new)
ax.set_xlim(-35, 300); ax.set_ylim(1e-12, 0.3)
ax.text(0.98, 0.55, args.approximant + ': smooth QNM decay,\nno end-of-data artefact', transform=ax.transAxes, ha='right', fontsize=7)
ax.set_xlabel('time since merger peak $\\tau$ [$M_f$]'); ax.set_ylabel('$|\\psi_4|$ [$|h|_{\\rm peak}/M_f^2$]'); ax.legend(frameon=False, fontsize=7, loc='upper right')
ax.set_title('$|\\psi_4|$: the time window changes only the first ~20 $M_f$', loc='left')
try: panel_letter(ax, 'c')
except NameError: pass
fig.savefig(args.out, dpi=200, bbox_inches='tight'); print('saved', args.out)
