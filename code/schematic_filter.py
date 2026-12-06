#!/usr/bin/env python
"""Schematic of the backreaction-filter hypothesis (Sec. III): (a) (t, r_*) diagram -- the ingoing post-merger packet is absorbed, a new trapped
surface forms at the equal-area sphere r_*^eq, and the first reflection from the surface at r_*^wall meets it; components with |k| >~ k_c are
confined in the layer of tortoise thickness L_*, components with |k| < k_c are not and reach the barrier; (b) the confinement heuristic: a layer of
tortoise thickness L_* supports standing waves only for |k| >= pi/L_* = k_c; (c) the adopted filter S(k) applied to the computed first-reflection
spectrum (Boltzmann surface, reference run). Panels (a, b) are not to scale.  Writes <figdir>/fig_filter_schematic.png."""
import os, sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import echo_common as ec
O = sys.argv[1] if len(sys.argv) > 1 else '../runs/V0'; FIG = sys.argv[2] if len(sys.argv) > 2 else '../runs/V0/figs'
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False})
CE, CT, CB = '#2ca02c', '0.45', 'C3'          # escape band (green, as in the other figures), trapped (grey), Boltzmann survivor (red, the paper's Boltzmann colour)
fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.1), gridspec_kw=dict(width_ratios=[1.25, 1.0, 1.0])); fig.subplots_adjust(wspace=0.30)
def letter(ax, l): ax.text(-0.12, 1.04, l, transform=ax.transAxes, fontweight='bold', fontsize=10)
def wiggle(ax, x0, t0, x1, lam, amp, **kw):
    """sinusoid of wavelength lam (in r_*) carried along the null line from (x0, t0) to (x1, t0 + |x1 - x0|)"""
    s = np.linspace(0, abs(x1 - x0), 1500); d = np.sign(x1 - x0); x = x0 + d*s; t = t0 + s
    off = amp*np.sin(2*np.pi*s/lam); nx, nt = -1/np.sqrt(2), d/np.sqrt(2)                 # unit normal to the null direction (1, d)/sqrt2 in (x, t)... rotated
    ax.plot(x + off*nt*0 + off*(-d)/np.sqrt(2)*0 + off*0.7, t - off*0.7*d, **kw)
# ---------------- (a) spacetime diagram (schematic, not to scale)
ax = axs[0]; xw, xeq, xb = -9.0, -3.0, 1.0; T0 = -3.0                     # surface, mapped new horizon, barrier peak; start of the ingoing packet
def along(x0, t0, x1, lam, amp, d=+1, n=1500):
    """points of a sinusoid of tortoise wavelength lam carried along the null line t = t0 + d (x - x0), x from x0 to x1"""
    s = np.linspace(0, abs(x1 - x0), n); x = x0 + np.sign(x1 - x0)*s; t = t0 + d*(x - x0)
    nx, nt = -d/np.sqrt(2), 1/np.sqrt(2); w = amp*np.sin(2*np.pi*s/lam); return x + w*nx, t + w*nt
ax.axvspan(xb - 0.4, xb + 0.4, color='0.85', lw=0, zorder=0); ax.text(xb, -2.9, 'potential\nbarrier', ha='center', va='bottom', fontsize=6.5)
ax.plot([xw, xw], [-3.2, 24.5], color='k', lw=2.2); ax.text(xw + 0.2, -2.9, 'reflecting surface', ha='left', va='bottom', fontsize=6.5)
x_start = xb + 3.0
for dt, al in ((0.0, 0.45), (0.5, 0.95), (1.0, 0.45)): ax.plot([x_start, xw], [T0 + dt, T0 + dt + (x_start - xw)], color='C1', lw=0.9, alpha=al)
tform = T0 + 1.0 + (x_start - xeq)                                       # packet tail crosses r_eq: the new trapped surface has formed
ax.fill_between([xw, xeq], tform, 24.5, color='0.93', lw=0, zorder=0)
ax.plot([xeq, xeq], [tform, 24.5], color='k', ls='--', lw=1.0); ax.text(xeq + 0.15, 24.2, 'new trapped surface\n(equal-area sphere)', ha='left', va='top', fontsize=6.5)
ax.text(-8.7, 3.3, 'ingoing post-merger\npacket (absorbed)', color='C1', fontsize=6.5, ha='left', va='top')
ax.annotate('', xy=(xw, 22.0), xytext=(xeq, 22.0), arrowprops=dict(arrowstyle='<->', lw=0.8, color='k')); ax.text((xw + xeq)/2, 22.35, r'layer, thickness $L_*$', ha='center', fontsize=6.5)
t_ref = T0 + 0.5 + (x_start - xw); t_eq = t_ref + (xeq - xw)
ax.plot(*along(xw, t_ref, xeq, 0.42, 0.13), color=CT, lw=0.9)                      # |k| >~ k_c component: ends at the new trapped surface
ax.plot(*along(xw, t_ref, x_start + 0.6, 7.0, 0.28), color=CE, lw=1.5)                # |k| < k_c component: crosses it
ax.plot([xeq], [t_eq], 'x', color=CT, ms=7, mew=1.6); ax.text(xeq - 0.35, t_eq + 0.3, r'$|k|\gtrsim k_c$: confined', color='0.3', fontsize=6.5, ha='right', va='bottom')
ax.annotate('', xy=(x_start + 1.0, t_ref + x_start + 1.0 - xw), xytext=(x_start + 0.5, t_ref + x_start + 0.5 - xw), arrowprops=dict(arrowstyle='->', color=CE, lw=1.5))
ax.text(xb + 0.6, t_ref + (xb - xw) - 3.2, r'$|k|<k_c$: echo' + '\n(partly transmitted)', color=CE, fontsize=6.5, ha='left', va='top')
ax.text(xw + 0.25, t_ref + 5.3, 'first reflection', fontsize=6.5, ha='left')
ax.set_xlim(-10.2, 5.2); ax.set_ylim(-3.3, 24.8); ax.set_xticks([xw, xeq, xb]); ax.set_xticklabels([r'$r_*^{\rm wall}$', r'$r_*(r_{\rm eq})$', r'$r_*^{\rm max}$'])
ax.set_yticks([]); ax.set_xlabel(r'tortoise coordinate $r_*$ (not to scale)', labelpad=6); ax.set_ylabel(r'time $t$')
ax.set_title('Absorption forms a trapped surface that the reflection meets', loc='left', fontsize=7.5); letter(ax, 'a')
# ---------------- (b) confinement heuristic
ax = axs[1]; xx = np.linspace(0, 1, 600)
rows = ((3, r'$|k|=3\pi/L_*>k_c$: standing wave fits, confined', '0.3'), (1, r'$|k|=\pi/L_*=k_c$: lowest standing wave', 'k'), (0.5, r'$|k|=k_c/2$: no standing wave, not confined', CE))
for i, (n, lab, col) in enumerate(rows):
    y0 = 2.0 - 1.0*i; ax.plot(xx, y0 + 0.32*np.sin(n*np.pi*xx), color=col, lw=1.3)
    if n < 1: xo = np.linspace(1, 1.9, 300); ax.plot(xo, y0 + 0.32*np.sin(n*np.pi*xo), color=col, lw=1.3, ls=':')
    ax.text(0.0, y0 + 0.42, lab, fontsize=6.5, color=col, va='bottom')
for xv in (0, 1): ax.axvline(xv, color='k', lw=1.6 if xv == 0 else 1.0, ls='-' if xv == 0 else '--')
ax.text(0.03, -0.55, 'reflecting\nsurface', ha='left', va='center', fontsize=6.5); ax.text(1.03, -0.55, 'new trapped\nsurface', ha='left', va='center', fontsize=6.5)
ax.set_xlim(-0.12, 1.95); ax.set_ylim(-1.15, 2.85); ax.set_yticks([]); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(['0', r'$L_*/2$', r'$L_*$'])
ax.set_xlabel(r'tortoise distance from the surface ($\lambda_*=2\pi/|k|$)', labelpad=6)
ax.set_title(r'A layer of thickness $L_*$ confines only $|k|\geq\pi/L_*$', loc='left', fontsize=7.5); letter(ax, 'b')
# ---------------- (c) the filter on the computed first reflection
d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
wf, kf = d['omega'], d['k']; Mf, chif = prm['M_f_Msun'], prm['chi_f']
br = ec.backreaction_net(prm, Mf, chif, P['E_RD_phys_Msun']/Mf, prm['J_over_E_spectral'], 1.0); kc = br['kc']
a_in0 = d['A_trans']*d['incident_psi4_spectrum_rstar_m20']*np.exp(1j*kf*prm['rstar_ref_M'])
h1 = np.abs(d['T_SN_to_psi4inf'].astype(complex)*d['R_wall']*d['sqrt_fin_over_fout']*a_in0*(-2/wf**2))
x = kf/kc; sel = np.abs(x) <= 3.6; S = ec.window(kf, kc); norm = h1[sel].max()
ax = axs[2]; ax.axvspan(-1.3, 1.3, color=CE, alpha=0.15, lw=0)
for side in (-1, 1): ax.axvspan(1.3*side, 3.6*side, color='0.9', lw=0, zorder=0)
ax.plot(x[sel], h1[sel]/norm, color='0.55', lw=1.0, label='first reflection (Boltzmann surface)')
ax.plot(x[sel], S[sel], color='k', lw=1.0, ls='--', label=r'backreaction filter $S(k)$')
ax.plot(x[sel], S[sel]*h1[sel]/norm, color=CB, lw=2.0, label='survivor of the effective horizon backreaction')
ax.text(0, 1.06, 'escape band', color=CE, ha='center', fontsize=6.5); ax.text(2.45, 1.06, 'confined', color='0.3', ha='center', fontsize=6.5); ax.text(-2.45, 1.06, 'confined', color='0.3', ha='center', fontsize=6.5)
ax.annotate(r'threshold $\omega=m\Omega_H$', xy=(0, 0.015), xytext=(0, 0.42), ha='center', fontsize=6.5, arrowprops=dict(arrowstyle='->', lw=0.7))
ax.set_xlim(-3.6, 3.6); ax.set_ylim(0, 1.15); ax.set_xlabel(r'$k/k_c=(\omega-m\Omega_H)/k_c$'); ax.set_ylabel(r'$|\tilde h|$ (normalised)')
ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.93)); ax.set_title(r'The backreaction filter keeps $|k|\lesssim k_c$ of the first reflection', loc='left', fontsize=7.5); letter(ax, 'c')
fig.savefig(f'{FIG}/fig_filter_schematic.png', dpi=220, bbox_inches='tight')
r = fig.canvas.get_renderer(); tx = [(t, t.get_window_extent(r)) for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]
ov = [(a.get_text()[:30], b.get_text()[:30]) for i, (a, ba) in enumerate(tx) for b, bb in tx[i+1:] if ba.overlaps(bb)]
print('-> fig_filter_schematic.png; k_c =', f'{kc:.5f}/M; text overlaps:', ov)
