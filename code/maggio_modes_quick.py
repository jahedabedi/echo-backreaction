import json, sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '.'); import echo_common as ec
O = sys.argv[1] if len(sys.argv) > 1 else '../runs/V0'      # run directory: python maggio_modes_quick.py [../runs/GW231123]
d = np.load(f'{O}/echo_spectra.npz'); prm = json.load(open(f'{O}/params_for_backreaction.json')); P = json.load(open(f'{O}/params.json'))
wf = d['omega']; kf = d['k']; R_in = d['R_in_SN']; T = d['T_SN_to_psi4inf']; sq = d['sqrt_fin_over_fout']
chi = prm['chi_f']; Mf = prm['M_f_Msun']; rsw = prm['rstar_wall_M']; mOm = wf[0] - kf[0]; TH = prm['T_H_over_Minv']
br = ec.backreaction_net(prm, Mf, chi, P['E_RD_phys_Msun']/Mf, prm['J_over_E_spectral'], 1.0); kc = br['kc']
rp = 1 + np.sqrt(1 - chi**2); rm = 1 - np.sqrt(1 - chi**2); l = 2; beta22 = 1/225.
print(f"mOmega_H={mOm:.5f}/M  r*_wall={rsw:.1f} M  k_c={kc:.5f}/M  L*={br['Lstar']:.1f} M  T_H={TH:.4f}/M")
# Maggio, Cardoso, Dolan & Pani (arXiv:1807.08840) Eqs. (29)-(30), s=-2, l=m=2 (q >= 1), |r*0| = |r*_wall|
print("q  parity  k_q/k_c   in band?  M omega_R    M omega_I(Eq.45)   tau_Eq45 [M]")
modes = []; rows = []
for q in range(1, 6):
    k = -np.pi*(q + 1)/(2*abs(rsw)); wR = mOm + k
    wI = -beta22/abs(rsw)*(2*rp/(rp - rm))*(wR*(rp - rm))**(2*l + 1)*(wR - mOm)
    modes.append((q, k, wR, wI)); print(f"{q}  {'axial' if q % 2 == 0 else 'polar'}  {k/kc:+.3f}    {'yes' if abs(k) < 1.3*kc else 'no '}      {wR:.5f}   {wI:+.3e}        {1/abs(wI):.2e}")
# exact Kerr barrier data: |R_BH|^2 (energy-normalised loop magnitude for a perfect wall) and transmission at the mode frequencies
loopP = np.abs(R_in*sq)          # |R_BH| on energy-normalised amplitudes (perfect wall, |R_w| = 1)
ph = np.unwrap(np.angle(R_in*sq*np.exp(-2j*kf*rsw))); tau_rt = np.gradient(ph, wf)    # round-trip group delay of the loop
print("\nexact barrier data at the mode frequencies:")
print("q  |R_BH|^2-1 (=-Gamma)   round-trip delay [M]   M omega_I perfect   M omega_I Boltzmann   |T|/|T|(k=1.3k_c)")
iT = np.argmin(np.abs(kf - 1.3*kc))
for q, k, wR, wI in modes:
    j = np.argmin(np.abs(kf - k)); RB = np.exp(-abs(k)/(2*TH))
    wIP = np.log(loopP[j])/abs(tau_rt[j]); wIB = np.log(loopP[j]*RB)/abs(tau_rt[j])
    rows.append(dict(q=q, k_over_kc=k/kc, MwR=wR, MwI_eq30=wI, MwI_exact_perfect=wIP, MwI_exact_boltzmann=wIB, Z_exact=loopP[j]**2 - 1, ratio_exact_eq30=wIP/wI,
                     Z_lowfreq=4*abs(rsw)*wI, damping_over_growth=abs(wIB)/wIP))      # Z_lowfreq: the amplification behind Eq. (30), omega_I = Z/(4|r*0|)
    print(f"{q}  {loopP[j]**2 - 1:+.3e}            {abs(tau_rt[j]):.0f}                 {wIP:+.3e}          {wIB:+.3e}            {abs(T[j])/abs(T[iT]):.3f}")

json.dump(dict(rows=rows, rstar_wall=rsw, kc=kc, mOmega_H=mOm, chi_f=chi, Z_max_on_grid=float((loopP**2 - 1).max()), Mw_at_Z_max=float(wf[np.argmax(loopP**2 - 1)])), open(f'{O}/maggio_modes.json', 'w'), indent=1)
