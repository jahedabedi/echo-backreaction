#!/usr/bin/env python
"""Figure of the multi-mode echo study (fig_modes.png): (a) greybody factors Gamma_lm(w) with the escape bands at m Omega_H; (b) per-mode ingoing
(ringdown) energy and echo energy relative to (2,2); (c) orientation-averaged re-formed Boltzmann SNR versus remnant mass in CE (410 Mpc) and DECIGO (3 Gpc)."""
import json, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = sys.argv[1] if len(sys.argv) > 1 else '../runs/modes/NRHybSur3dq8'; FIG = sys.argv[2] if len(sys.argv) > 2 else '../runs/V0/figs'
R = json.load(open(f'{D}/modes_survivor.json')); F = {k_: v_ for k_, v_ in json.load(open(f'{D}/modes_factors.json')).items() if not k_.startswith('_')}; OmH = json.load(open('../runs/V0/params_for_backreaction.json'))['Omega_H']; kc = 7.151e-3
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.3, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.frameon': False})
COL = {'2,2': 'k', '3,3': 'C0', '4,4': 'C2', '5,5': 'C8', '2,1': 'C1', '3,2': 'C4', '2,0': 'C3', '3,0': 'C6', '3,1': 'C5', '4,3': 'C9', '4,2': 'C7'}
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9)); fig.subplots_adjust(wspace=0.32)
ax = axs[0]
for lm in ('2,2', '3,3', '4,4', '5,5', '2,1', '3,2', '2,0'):
    l, m = map(int, lm.split(',')); d = np.load(f'{D}/L{l}M{m}/echo_spectra.npz'); w, G = d['omega'], d['Gamma']; ok = G > 0
    ax.semilogy(w[ok], G[ok], color=COL[lm], lw=1.0, label=f'$({l},{m})$')
    lo, hi = max(m*OmH - 1.3*kc, 1e-4), m*OmH + 1.3*kc; ax.axvspan(lo, hi, color=COL[lm], alpha=0.25, lw=0)
    ax.plot([F[lm]['wR']], [np.interp(F[lm]['wR'], w, G)], 'o', ms=3, color=COL[lm])
ax.set_xlim(0, 1.7); ax.set_ylim(1e-22, 2); ax.set_xlabel(r'$M_f\omega$'); ax.set_ylabel(r'greybody factor $\Gamma_{\ell m}(\omega)$')
ax.legend(loc='lower right', ncol=2, title='mode', title_fontsize=6.5); ax.set_title(r'escape bands at $m\Omega_H$ (shaded); dots: Re $\omega_{\ell m0}$', loc='left', fontsize=7)
ax.text(-0.14, 1.04, 'a', transform=ax.transAxes, fontweight='bold', fontsize=10)
ax = axs[1]; order = sorted(F, key=lambda lm: -F[lm]['E_echo_rel22']); x = np.arange(len(order))
ax.bar(x - 0.2, [F[lm]['E_RD_rel22'] for lm in order], 0.4, color='0.75', label='ingoing (ringdown) energy')
ax.bar(x + 0.2, [F[lm]['E_echo_rel22'] for lm in order], 0.4, color='C0', label='echo energy, re-formed Boltzmann')
ax.set_yscale('log'); ax.set_ylim(1e-33, 3); ax.set_xticks(x); ax.set_xticklabels([f'({lm})' for lm in order], rotation=60, fontsize=6.5)
ax.set_ylabel('relative to $(2,2)$'); ax.legend(loc='upper right'); ax.set_title('energy per mode (both signs of $m$)', loc='left', fontsize=7)
ax.text(-0.14, 1.04, 'b', transform=ax.transAxes, fontweight='bold', fontsize=10)
ax = axs[2]
for lm in ('2,2', '3,3', '4,4', '2,1', '3,2', '5,5', '2,0'):
    for det, ls_, c in (('CE', '-', 0.16), ('DECIGO', '--', 0.4)):
        rows = [r for r in R['modes'][lm]['rows'] if r['det'] == det]; M = np.array([r['M'] for r in rows]); y = np.sqrt(c)*np.array([r['ref_B'][1] for r in rows]); ok = y > 0
        ax.loglog(M[ok], y[ok], ls_, marker='o', ms=2.2, lw=0.9, color=COL[lm], label=f'({lm})' if det == 'CE' else None)
ax.axhline(8, color='0.5', ls=':', lw=0.8); ax.set_ylim(1e-12, 1e3); ax.set_xlabel(r'remnant mass $M_f$ [$M_\odot$]'); ax.set_ylabel('orientation-averaged SNR (re-formed Boltzmann)')
ax.legend(loc='lower right', ncol=2); ax.text(0.03, 0.97, 'solid: CE, 410 Mpc\ndashed: DECIGO, 3 Gpc', transform=ax.transAxes, va='top', fontsize=6.3)
ax.set_title('detectability by mode', loc='left', fontsize=7); ax.text(-0.14, 1.04, 'c', transform=ax.transAxes, fontweight='bold', fontsize=10)
fig.savefig(f'{FIG}/fig_modes.png', dpi=200, bbox_inches='tight'); print('->', f'{FIG}/fig_modes.png')
