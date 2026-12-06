#!/usr/bin/env python
"""Mode-by-mode IMR strain h_lm(t) of the GW150914-like source (source-frame m1=36, m2=29 Msun at z=0.09, i.e. detector-frame 39.24 + 31.61 Msun; chi1z=0.3, chi2z=-0.1, 410 Mpc), for the multi-mode echo study.
Model: NRHybSur3dq8 (gwsurrogate; aligned spins; modes l<=4 and (5,5), including m=0) and, for cross-checks, IMRPhenomTHM (lalsimulation).
Convention: h_+ - i h_x = sum_lm h_lm  _{-2}Y_lm(iota, phi), the same as the pipeline (positive frequencies for m>0 in the e^{-i w t} convention).
Writes ../runs/modes/source_modes_<model>.npz with t [s] (0 at the |h22| peak) and h_l_m arrays."""
import os, sys, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--model', default='NRHybSur3dq8'); ap.add_argument('--out', default='../runs/modes'); A = ap.parse_args()
Z = 0.09; m1, m2, s1z, s2z, D = 36.0*(1 + Z), 29.0*(1 + Z), 0.3, -0.1, 410.0; dt = 1/16384; os.makedirs(A.out, exist_ok=True)      # detector-frame masses of the GW150914-like source (source frame 36 + 29 Msun, z = 0.09)
if A.model == 'NRHybSur3dq8':
    import gwsurrogate as gws; sur = gws.LoadSurrogate('NRHybSur3dq8')
    t, h, _ = sur(m1/m2, [0, 0, s1z], [0, 0, s2z], dt=dt, f_low=20.0, M=m1 + m2, dist_mpc=D, units='mks')
    modes = {k: np.asarray(v) for k, v in h.items()}
elif A.model == 'IMRPhenomTHM':
    import lal, lalsimulation as ls
    MS = lal.MSUN_SI; P = lal.CreateDict()
    hl = ls.SimInspiralChooseTDModes(0.0, dt, m1*MS, m2*MS, 0, 0, s1z, 0, 0, s2z, 20.0, 20.0, D*1e6*lal.PC_SI, P, 5, ls.GetApproximantFromString('IMRPhenomTHM'))
    modes = {}; node = hl
    while node is not None:
        modes[(node.l, node.m)] = node.mode.data.data.copy(); n = node.mode.data.length; t0 = float(node.mode.epoch); node = node.next
    t = t0 + dt*np.arange(n)
else: raise SystemExit('unknown model')
ip = np.argmax(np.abs(modes[(2, 2)])); t = t - t[ip]
np.savez_compressed(f'{A.out}/source_modes_{A.model}.npz', t=t, **{f'h_{l}_{m}': v for (l, m), v in modes.items()})
Y22 = np.sqrt(5/(4*np.pi)); w22 = np.gradient(np.unwrap(np.angle(modes[(2, 2)])), t)[ip]
print(f"{A.model}: {len(modes)} modes {sorted(modes)}; |h22| peak x Y22(0) = {np.abs(modes[(2, 2)][ip])*Y22:.4e}; d arg h22/dt at peak = {w22:.1f} rad/s; data after peak: {t[-1]*1e3:.1f} ms")
for (l, m) in sorted(modes):
    if m >= 0: print(f"   ({l},{m}): peak |h_lm|/|h22| = {np.abs(modes[(l, m)]).max()/np.abs(modes[(2, 2)][ip]):.4f} at t = {t[np.argmax(np.abs(modes[(l, m)]))]*1e3:+.2f} ms")
