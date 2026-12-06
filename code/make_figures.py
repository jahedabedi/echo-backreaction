#!/usr/bin/env python
"""make_figures.py -- publication figures for the echo draft, built only from the outputs of kerr_echo_pipeline.py (default ./out).
Usage: python make_figures.py [--out out] [--figdir figures]
Produces: fig1_ingoing_packet.png, fig2_leak_and_validation.png, fig3_boltzmann_echo.png, fig4_imr_plus_echoes.png, fig5_echo_dip.png,
          fig6_detectability.png, fig7_backreaction.png, fig8_backreaction_detectability.png, figA1_window.png"""
import os, json, csv, argparse, numpy as np, warnings; warnings.filterwarnings('ignore')
for k_, v_ in [('XDG_CONFIG_HOME', 'astropy_cfg'), ('XDG_CACHE_HOME', 'astropy_cache')]:
    os.makedirs(v_, exist_ok=True); os.environ[k_] = os.path.abspath(v_)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='out'); ap.add_argument('--figdir', default='figures'); A = ap.parse_known_args()[0]
OUT, FIG = A.out, A.figdir; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left'})
def letter(ax, s): ax.text(-0.12, 1.08, s, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='right')
MSUN_S = 4.925491025543576e-06; Msun = 1.98847e30; G_SI, c_SI, hbar = 6.6743e-11, 2.99792458e8, 1.054571817e-34; M_Pl = np.sqrt(hbar*c_SI/G_SI)
P = json.load(open(f'{OUT}/params.json')); S = np.load(f'{OUT}/echo_spectra.npz'); TD = np.load(f'{OUT}/td_run.npz'); BRP = json.load(open(f'{OUT}/params_for_backreaction.json'))
Mf, chif, Mf_s = P['Mf'], P['chif'], P['Mf']*MSUN_S; m = 2; rp = P['r_plus']; a = chif; OmH = P['OmH']; T_H = P['T_H']; wR = P['w220'][0]
wf, kf = S['omega'], S['k']; Gam = S['Gamma']; R_in = S['R_in_SN']; T = S['T_SN_to_psi4inf']; Atr = S['A_trans']; sq = S['sqrt_fin_over_fout']; R_B = S['R_wall']; I_in = S['incident_psi4_spectrum_rstar_m20']
S_E = S['echo_psi4_spectrum_equalE']; u = S['u']; h_echo = S['h_echo_equalE']; h_prim = S['h_primary']; dwf = wf[1]-wf[0]
rs_wall = BRP['rstar_wall_M']; scaleE = BRP['scaleE']
_d0 = np.array(list(csv.reader(open(f'{OUT}/imr_plus_boltzmann_echoes.csv')))[1:], float); pkh = np.abs(_d0[:, 1] - 1j*_d0[:, 2]).max()
a_in0 = Atr*I_in*np.exp(1j*kf*(-20.0)); W = R_B*np.exp(-2j*kf*rs_wall)*sq; loop = R_in*W
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import echo_common as _ect; taper = _ect.edge_taper(wf)        # edge tapers at the ends of the stored frequency grid (0.25-0.28 and 0.70-0.75 for the GW150914-like run; the grid follows the threshold with spin)
def to_time(Sw, uu):
    out = np.zeros(len(uu), complex)
    for i0 in range(0, len(uu), 2000): us = uu[i0:i0+2000]; out[i0:i0+2000] = (np.exp(-1j*np.outer(us, wf)) @ (Sw*(-2/wf**2)))*dwf/(2*np.pi)
    return out
def echo_n(n): return T*W*(R_in*W)**(n-1)*a_in0*taper*scaleE
# ---------------- Fig 1: ingoing packet
fr = TD['frames']; tfr = TD['tfr']; rs = TD['rstar']; tp = TD['tp']; rs_ph = float(TD['rstar_ph']); r_ph = float(TD['r_ph']); rs_inj = float(TD['rs_inj']); tsh = float(TD['t_shift'])
Phi_hor = TD['Phi_hor']; Phi_far = TD['Phi_far']
fig = plt.figure(figsize=(12, 8.5)); gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.38, wspace=0.28)
ax = fig.add_subplot(gs[:, 0]); sel = (rs >= -120) & (rs <= 160)
im = ax.imshow(np.log10(fr[:, sel] + 1e-12), origin='lower', aspect='auto', extent=[rs[sel][0], rs[sel][-1], tfr[0], tfr[-1]], cmap='viridis', vmin=-9, vmax=-1)
ax.axvline(rs_ph, color='w', ls='--', lw=1); ax.text(rs_ph+3, tfr[-1]*0.94, 'light ring\n$r_{\\rm ph}=%.2f\\,M_f$' % r_ph, color='w', va='top', fontsize=8)
ax.axvline(rs_inj, color='orange', ls=':', lw=1.2); ax.text(rs_inj-3, tfr[-1]*0.94, 'injection\nsurface', color='orange', va='top', ha='right', fontsize=8)
ax.set_xlabel('tortoise coordinate $r_*$ [$M_f$]'); ax.set_ylabel('time $t$ [$M_f$]  (packet ramp centred at $t=%.0f\\,M_f$)' % tsh); ax.set_title('Ingoing ringdown packet falls to the horizon')
cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05); cb.set_label('$\\log_{10}|\\Phi|$  ($\\Phi = rR/\\Delta^2$, $s=-2$)'); letter(ax, 'a')
ax2 = fig.add_subplot(gs[0, 1]); jpk = np.argmax(np.abs(Phi_hor)); 
ax2.plot(tp - tsh, np.abs(Phi_hor), color='C0', lw=1.2, label='$|\\Phi|$ at $r_*=-100\\,M_f$'); ax2.plot(tp - tsh, Phi_hor.real, color='C0', lw=0.6, alpha=0.6, label='Re $\\Phi$')
ax2.set_xlim(tp[jpk]-tsh-130, tp[jpk]-tsh+90); ax2.set_xlabel('$t$ [$M_f$] (ramp centre at 0)'); ax2.set_ylabel('$\\Phi$ (norm. to $|h_{22}|_{\\rm peak}=1$)'); ax2.legend(frameon=False); ax2.set_title('Horizon-side waveform'); letter(ax2, 'b')
ax3 = fig.add_subplot(gs[1, 1]); sc3 = 10**np.ceil(-np.log10(np.abs(Phi_far).max()))
ax3.plot(tp - tsh, Phi_far.real*sc3, color='C3', lw=0.8, label='Re $\\Phi$ at $r_*=+150\\,M_f$ ($\\times10^{%d}$)' % np.log10(sc3)); ax3.plot(tp - tsh, np.abs(Phi_far)*sc3, color='C3', lw=1.3, label='$|\\Phi|$')
ax3.set_xlabel('$t$ [$M_f$]'); ax3.set_ylabel('leaked outgoing $\\Phi$'); ax3.legend(frameon=False, loc='upper left'); ax3.set_title('Spurious outgoing wave'); letter(ax3, 'c'); ax3.margins(x=0.02)
fig.savefig(f'{FIG}/fig1_ingoing_packet.png', dpi=200, bbox_inches='tight'); plt.close(fig)
# ---------------- Fig 2: leak scan + validation
scan = P['scan']; d_ = [(-float(s[0]), s[3]) for s in scan if not s[0].startswith('naive')]; nv = [s for s in scan if s[0].startswith('naive')]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(10, 3.8)); fig.subplots_adjust(wspace=0.35)
b1.semilogy([d for d, f in d_], [f for d, f in d_], 'o-', color='C0', label='co-rotating WKB ingoing ansatz')
if nv: b1.semilogy([5.0], [nv[0][3]], 's', color='C3', label='naive flat-space left-mover')
b1.set_xlabel('injection depth inside light ring, $r_*^{\\rm ph}-r_*^{\\rm inj}$ [$M_f$]'); b1.set_ylabel('$E_{\\rm leak}^{\\infty}/E_{\\rm H}$'); b1.set_title('Outgoing leak versus injection depth'); b1.legend(frameon=False); b1.margins(0.08); letter(b1, 'a')
b2.plot(wf, Gam, color='k', lw=1.3, label='$\\Gamma_{22}(\\omega)$, exact frequency-domain Teukolsky')
b2.axvline(wR, color='0.6', ls='--', lw=0.8); b2.text(wR+0.008, 0.08, 'Re $\\omega_{220}$', color='0.4', fontsize=7); b2.axvline(m*OmH, color='0.6', ls=':', lw=0.8); b2.text(m*OmH+0.005, 0.95, '$m\\Omega_H$\n(superradiant\nbelow)', color='0.4', ha='left', va='top', fontsize=7)
b2.set_xlabel('$M_f\\omega$'); b2.set_ylabel('greybody factor $\\Gamma_{22}$'); b2.set_title('Kerr $\\chi=%.3f$, $\\ell=m=2$, $s=-2$' % chif); b2.legend(frameon=False, loc='center right'); b2.set_xlim(0.25, 0.75); letter(b2, 'b')
fig.savefig(f'{FIG}/fig2_leak_and_validation.png', dpi=200, bbox_inches='tight'); plt.close(fig)
# ---------------- Fig 3: Boltzmann echo
dt_echo = P['dt_echo_M']
fig = plt.figure(figsize=(12, 8.5)); gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)
ax = fig.add_subplot(gs[0, 0]); ax.plot(wf, Gam, color='C0', label='$\\Gamma(\\omega)$ barrier transmission'); ax.plot(wf, np.abs(R_in)**2*sq**2, color='C1', label='$|\\mathcal{R}_{\\rm BH}|^2$ barrier reflection (inside)')
ax.plot(wf, R_B**2, color='C3', label='$|\\mathcal{R}_{\\rm wall}|^2=e^{-|\\omega-m\\Omega_H|/T_H}$'); ax.plot(wf, np.abs(loop)**2, color='k', ls='--', lw=1, label='round-trip gain')
ax.axvline(m*OmH, color='0.6', lw=0.8, ls=':'); ax.axvline(wR, color='0.6', lw=0.8, ls='--'); ax.text(m*OmH-0.005, 0.55, '$m\\Omega_H$', ha='right', color='0.4', fontsize=7); ax.text(wR+0.005, 0.3, 'Re $\\omega_{220}$', color='0.4', fontsize=7)
ax.set_xlabel('$M_f\\omega$'); ax.set_ylabel('energy coefficient'); ax.set_ylim(-0.02, 1.08); ax.legend(frameon=False, loc='center right'); ax.set_title('Boltzmann wall reflects only near $\\omega=m\\Omega_H$'); letter(ax, 'a')
ax = fig.add_subplot(gs[0, 1])
# primary ringdown spectrum (windowed psi4 -> strain), same normalisation as the echo spectrum
prim = np.load(f'{OUT}/td_run.npz'); 
from scipy.interpolate import CubicSpline as _CS
_dat = np.array(list(csv.reader(open(f'{OUT}/imr_plus_boltzmann_echoes.csv')))[1:], float); _t = _dat[:, 0]/Mf_s; _h = (_dat[:, 1] - 1j*_dat[:, 2] - (_dat[:, 3] - 1j*_dat[:, 4]))/pkh
_du = _t[1]-_t[0]; _n = 2**18; _w = -2*np.pi*np.fft.fftfreq(_n, d=_du); _H = np.fft.fft(_h*(_t > BRP['tau0_M']), _n)*_du; _o = np.argsort(_w)
ax.semilogy(_w[_o], np.abs(_H[_o]), color='0.5', lw=1, label='primary ringdown $|\\tilde h|$ (after window start)')
ax.semilogy(wf, np.abs(-2*S_E/wf**2), color='C3', lw=0.7, label='echoes $|\\tilde h_{\\rm echo}|$ ($E_{\\rm in}=E_{\\rm RD}$)'); ax.set_ylim(1e-3, 3e2)
ax.set_xlim(0.38, 0.6); ax.set_xlabel('$M_f\\omega$'); ax.set_ylabel('$|\\tilde h|$ (norm. units)'); ax.axvline(m*OmH, color='0.6', lw=0.8, ls=':'); ax.legend(frameon=False, loc='upper right'); ax.set_title('Echo spectrum: resonance comb, spacing $\\pi/|r_*^{\\rm wall}|$'); letter(ax, 'b')
ax = fig.add_subplot(gs[1, 0]); ts = u*Mf_s
ax.semilogy(ts, np.abs(h_prim)+1e-12, color='0.4', lw=1, label='primary (' + BRP.get('approximant', 'SEOBNRv4') + ' $h_{22}$)'); ax.semilogy(ts, np.abs(h_echo)+1e-12, color='C3', lw=0.8, label='echoes, $E_{\\rm in}=E_{\\rm RD}$, $\\phi_0=0$')
ax.set_ylim(1e-6, 2); ax.set_xlim(0, 3.0); ax.set_xlabel('time after merger peak [s]  ($M_f=%.1f\\,M_\\odot$)' % Mf); ax.set_ylabel('$|h|/|h|_{\\rm peak}$'); ax.legend(frameon=False, loc='upper right')
ax.set_title('Echo train: $\\Delta t_{\\rm echo}=%.3f$ s, first echo %.1f%% of peak' % (P['dt_echo_s'], 100*np.abs(h_echo).max())); letter(ax, 'c')
ax = fig.add_subplot(gs[1, 1]); jp = np.argmax(np.abs(h_echo)); sel = (u > u[jp]-200) & (u < u[jp]+600)
ax.plot(ts[sel], h_echo[sel].real, color='C3', lw=0.8, label='Re $h_{\\rm echo}$'); ax.plot(ts[sel], np.abs(h_echo[sel]), color='k', lw=1, label='$|h_{\\rm echo}|$')
ax.set_xlabel('time after merger peak [s]'); ax.set_ylabel('$h_{\\rm echo}/|h|_{\\rm peak}$'); ax.legend(frameon=False, loc='upper right'); ax.set_title('First echo'); letter(ax, 'd'); ax.margins(x=0.02)
fig.savefig(f'{FIG}/fig3_boltzmann_echo.png', dpi=200, bbox_inches='tight'); plt.close(fig)
# ---------------- Fig 4: joined template h+, hx
rows = list(csv.reader(open(f'{OUT}/imr_plus_boltzmann_echoes.csv'))); hdr = rows[0]; dat = np.array(rows[1:], float)
t_full, hp_tot, hx_tot, hp_e = dat[:, 0], dat[:, 1], dat[:, 2], dat[:, 3]
pk = np.abs(hp_tot + 1j*hx_tot).max(); dte = P['dt_echo_s']
fig = plt.figure(figsize=(12, 9)); gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1, 1], hspace=0.5, wspace=0.3)
ax = fig.add_subplot(gs[0, :]); ax.plot(t_full, hp_tot, color='C0', lw=0.6, label='$h_+$'); ax.plot(t_full, hx_tot, color='C3', lw=0.6, alpha=0.8, label='$h_\\times$'); sel = t_full > 0.1
ax.plot(t_full[sel], 20*hp_e[sel], color='0.55', lw=0.5, zorder=0, label='echo-only $h_+$ ($\\times 20$)')
ax.set_xlim(-0.25, 1.3); ax.set_xlabel('time relative to merger peak [s]'); ax.set_ylabel('strain (410 Mpc, face-on)')
for n in range(1, 5): ax.axvline(n*dte, color='0.75', lw=0.6, ls=':')
for n in range(1, 4): ax.text(n*dte, 0.7*pk, 'echo %d' % n, ha='center', color='0.3', fontsize=7)
ax.legend(frameon=False, loc='upper right'); ax.set_title('IMR + Boltzmann echoes ($E_{\\rm in}=E_{\\rm RD}$, $\\phi_0=0$)'); letter(ax, 'a')
def zoom(axz, t0, t1, L, title):
    s = (t_full > t0) & (t_full < t1); axz.plot(t_full[s], hp_tot[s], color='C0', lw=0.7); axz.plot(t_full[s], hx_tot[s], color='C3', lw=0.7, alpha=0.8)
    axz.set_xlim(t0, t1); axz.set_xlabel('time rel. peak [s]'); axz.set_title(title); letter(axz, L); axz.margins(y=0.08); axz.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
zoom(fig.add_subplot(gs[1, 0]), -0.15, 0.06, 'b', 'inspiral–merger–ringdown')
for i, (L, n) in enumerate([('c', 1), ('d', 2), ('e', 3), ('f', 4)]):
    axz = fig.add_subplot(gs[1 + (i+1)//3, (i+1) % 3]); zoom(axz, n*dte - 0.07, n*dte + 0.09, L, 'echo %d' % n)
zoom(fig.add_subplot(gs[2, 2]), 1.2, 3.0, 'g', 'late train')
fig.axes[1].set_ylabel('strain'); fig.axes[4].set_ylabel('strain')
fig.savefig(f'{FIG}/fig4_imr_plus_echoes.png', dpi=200, bbox_inches='tight'); plt.close(fig)
# ---------------- Fig 5: echo dip
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4)); fig.subplots_adjust(wspace=0.35)
ax = axs[0]
for n, c in [(1, 'C0'), (2, 'C1'), (3, 'C3'), (4, 'C2')]: Sn = np.abs(-2*echo_n(n)/wf**2); ax.plot(kf, Sn/Sn.max(), color=c, lw=1, label='echo %d' % n)
ax.set_xlim(-0.15, 0.2); ax.axvline(0, color='0.6', ls=':', lw=0.8); ax.set_xlabel('$M_f(\\omega-m\\Omega_H)$'); ax.set_ylabel('$|\\tilde h_{\\rm echo}|$ (each normalised)'); ax.legend(frameon=False); ax.set_title('Each echo spectrum is split at $\\omega=m\\Omega_H$'); letter(ax, 'a')
ax = axs[1]; ax.plot(kf, np.abs(T)/np.abs(T).max(), color='k', lw=1, label='$|T|$ (horizon-out $\\to\\psi_4^\\infty$)'); ax.plot(kf, R_B, color='C3', lw=1, label='$\\mathcal{R}_{\\rm wall}$'); ax.plot(kf, np.sqrt(np.abs(1-Gam)), color='C1', lw=1, label='$|\\mathcal{R}_{\\rm BH}|$ (energy-norm.)')
ax.set_xlim(-0.15, 0.2); ax.axvline(0, color='0.6', ls=':', lw=0.8); ax.set_xlabel('$M_f(\\omega-m\\Omega_H)$'); ax.legend(frameon=False, loc='lower right'); ax.set_title('$|T|\\propto|k|$: sign change at $k=0$'); letter(ax, 'b')
ax = axs[2]; S3 = echo_n(3); j3 = 3*dt_echo; uu = np.arange(j3-150, j3+300, 0.5); h3 = to_time(S3, uu); h_lo = to_time(S3*(kf < 0), uu); h_hi = to_time(S3*(kf > 0), uu)
ax.plot(uu*Mf_s, np.abs(h3), color='k', lw=1.2, label='echo 3 envelope $|h|$'); ax.plot(uu*Mf_s, np.abs(h_lo), color='C0', lw=0.9, ls='--', label='lobe $\\omega<m\\Omega_H$ alone'); ax.plot(uu*Mf_s, np.abs(h_hi), color='C3', lw=0.9, ls='--', label='lobe $\\omega>m\\Omega_H$ alone')
ax.plot(uu*Mf_s, (h3*np.exp(1j*m*OmH*uu)).real, color='0.5', lw=0.6, label='Re$[h\\,e^{+im\\Omega_H u}]$ (demodulated)')
ax.set_xlabel('time rel. peak [s]'); ax.set_ylabel('strain / $|h|_{\\rm peak}$'); ax.legend(frameon=False, fontsize=6.5, loc='upper left'); ax.margins(y=0.1); ax.set_title('Echo 3: lobes and demodulated waveform'); letter(ax, 'c')
fig.savefig(f'{FIG}/fig5_echo_dip.png', dpi=200, bbox_inches='tight'); plt.close(fig)
# ---------------- Fig 6 / 8: detectability (from CSVs)
def rd(fn): return list(csv.DictReader(open(fn)))
det = rd(f'{OUT}/echo_detectability.csv'); cols = {'aLIGO (design)': 'C0', 'Einstein Telescope (ET-D)': 'C2', 'Cosmic Explorer': 'C1', 'LISA (4 yr)': 'C4'}
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6)); fig.subplots_adjust(wspace=0.35)
for nm in cols:
    rr = [r for r in det if r['detector'] == nm]; axs[0].loglog([float(r['M_msun']) for r in rr], [float(r['snr_echo']) for r in rr], 'o-', color=cols[nm], ms=3, lw=1, label=nm + (' @ 3 Gpc' if 'LISA' in nm else ' @ 410 Mpc'))
    axs[1].semilogx([float(r['M_msun']) for r in rr], [100*float(r['ratio']) for r in rr], 'o-', color=cols[nm], ms=3, lw=1, label=nm)
axs[0].axhline(8, color='0.5', ls=':', lw=0.8); axs[0].set_xlabel('remnant mass $M_f$ [$M_\\odot$]'); axs[0].set_ylabel('face-on echo SNR'); axs[0].legend(frameon=False, loc='lower right'); axs[0].set_title('Echo SNR vs remnant mass'); letter(axs[0], 'a')
axs[1].set_xlabel('remnant mass $M_f$ [$M_\\odot$]'); axs[1].set_ylabel('SNR$_{\\rm echo}$ / SNR$_{\\rm IMR}$ [%]'); axs[1].legend(frameon=False, loc='upper left'); axs[1].set_title('Echo-to-IMR SNR ratio'); letter(axs[1], 'b')
fig.savefig(f'{FIG}/fig6_detectability.png', dpi=200, bbox_inches='tight'); plt.close(fig)
import shutil
shutil.copy(f'{OUT}/backreaction/backreaction_detectability.png', f'{FIG}/fig8_backreaction_detectability.png')
if os.path.exists(f'{OUT}/psd_validation/psd_validation.png'): shutil.copy(f'{OUT}/psd_validation/psd_validation.png', f'{FIG}/figA2_psd_validation.png')
# ---------------- Fig 7: backreaction survivor (recomputed from spectra + BR csv)
brm = rd(f'{OUT}/backreaction/backreaction_escape_vs_mass.csv'); br62 = min(brm, key=lambda r: abs(float(r['M_msun'])-Mf)); kc = float(br62['k_c_per_M'])
S1 = echo_n(1); Sw = lambda k, kc, lo=0.7, hi=1.3: np.where(np.abs(k)/kc < lo, 1.0, np.where(np.abs(k)/kc > hi, 0.0, 0.5+0.5*np.cos(np.pi*(np.abs(k)/kc-lo)/(hi-lo))))
Sbr = S1*Sw(kf, kc); uu = np.arange(0.0, 4000.0, 0.5); h1 = to_time(S1, uu); hbr = to_time(Sbr, uu)
fig = plt.figure(figsize=(12, 3.8)); gs = fig.add_gridspec(1, 3, wspace=0.35)
ax = fig.add_subplot(gs[0, 0]); Ms = np.array([float(r['M_msun']) for r in brm]); ax.semilogx(Ms, [float(r['L_star_M']) for r in brm], color='C0'); ax.set_xlabel('remnant mass $M_f$ [$M_\\odot$]'); ax.set_ylabel('trapped-layer thickness $L_*$ [$M_f$]'); ax.set_title('$L_*$ grows only logarithmically with mass'); letter(ax, 'a')
ax = fig.add_subplot(gs[0, 1]); ax.semilogy(kf, np.abs(-2*S1/wf**2), color='0.4', lw=1, label='first echo, no backreaction'); ax.semilogy(kf, np.abs(-2*Sbr/wf**2)+1e-30, color='C3', lw=1.2, label='escaping part')
ax.axvspan(-kc, kc, color='C3', alpha=0.12); ax.set_xlim(-0.08, 0.2); ax.set_ylim(1e-3, 1e1); ax.set_xlabel('$M_f(\\omega-m\\Omega_H)$'); ax.set_ylabel('$|\\tilde h|$ (norm. units)'); ax.legend(frameon=False, loc='upper right'); ax.set_title('Only $|k|\\lesssim\\pi/L_*$ escapes'); letter(ax, 'b')
ax = fig.add_subplot(gs[0, 2]); sel = (uu > 400) & (uu < 3600); mag = 10**np.floor(np.log10(np.abs(h1).max()/np.abs(hbr).max()))
ax.plot(uu[sel]*Mf_s, h1[sel].real, color='0.6', lw=0.5, label='first echo, no backreaction ($h_+$)'); ax.plot(uu[sel]*Mf_s, hbr[sel].real*mag, color='C3', lw=0.6, label='surviving echo $\\times%d$ ($h_+$)' % mag); ax.plot(uu[sel]*Mf_s, np.abs(hbr[sel])*mag, color='k', lw=1.0, label='$|h|\\times%d$' % mag)
ax.set_xlabel('time after merger peak [s]'); ax.set_ylabel('$h/|h|_{\\rm peak}$ ($\\epsilon_E=1$)'); ax.legend(frameon=False, loc='upper right'); ax.margins(y=0.1); ax.set_title('Survivor: long faint packet at $m\\Omega_H$'); letter(ax, 'c')
fig.savefig(f'{FIG}/fig7_backreaction.png', dpi=200, bbox_inches='tight'); plt.close(fig)
json.dump(dict(survivor_peak_over_hpeak=float(np.abs(hbr).max()), first_echo_peak=float(np.abs(h1).max()), escaping_energy_fraction=float(np.sum(np.abs(Sbr)**2/wf**2)/np.sum(np.abs(S1)**2/wf**2)), k_c=kc, L_star=float(br62['L_star_M'])), open(f'{FIG}/fig7_numbers.json', 'w'), indent=1)
# ---------------- Fig A1: window
import sys, subprocess
rc = os.system(f'"{sys.executable}" window_comparison.py --approximant {BRP.get("approximant", "SEOBNRv4")} --centre {float(BRP["tau0_M"]) + float(BRP["wlen_M"])/2:g} --wlen {float(BRP["wlen_M"]):g} --out {FIG}/figA1_window.png > {FIG}/figA1_window.log 2>&1')
if rc != 0: print('WARNING: window_comparison.py failed, see', f'{FIG}/figA1_window.log')
print('figures written to', FIG)
