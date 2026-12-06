#!/usr/bin/env python
"""arrival_reflection_check.py -- which hole carries the first reflection: timing of the absorption against the reflection, and the arrival variant (Sec. III).

(1) Timing (units of the mass of the hole before absorption, M_i (printed as M_f in old logs); probe at r* = -20 M_f): arrival times of 1% / 99% of the gross packet energy and of the threshold component
    (group delay at w = m Omega_H), the layer L*, and the two events  E_tail = "99% of the energy is inside the final equal-area sphere"  and
    E_front = "the front (1%) reaches the Planck-distance surface".  Their Boyer-Lindquist time difference is smaller than their tortoise separation
    (spacelike), so their order depends on the time slicing; along in-going (advanced-time) slices the front reaches the surface first.
    A slice reflected at the surface meets the last in-going slice within (t99 - t_slice)/2 of r* above the surface; the rest of the layer and the
    barrier are crossed in the settled hole.
(2) Arrival variant: every in-going slice a(t_j) dt is reflected with the Boltzmann factor exp(-|w - mOm_j|/2T_j) and at the Planck-distance surface of the
    hole it finds at its arrival (trajectory of absorption_trajectory.py); the escape band S(k'; k_c) and the barrier are those of the settled hole.
    Compared with the default (everything on the settled hole): first-echo peak, central dip, SNR in every ground detector.
Output: <run>/figs/arrival_reflection.json (both reference sources) and a text summary on stdout."""
import os, sys, json, argparse, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import absorption_trajectory as at, echo_common as ec
ap_ = argparse.ArgumentParser(); ap_.add_argument('--run', default='../runs/V0'); ap_.add_argument('--run2', default='../runs/GW231123'); ap_.add_argument('--figdir', default=None); ARG = ap_.parse_args()
PS = ec.all_psds(HERE); MS = 4.925491025543576e-06; OUT = {}; DETS = ('aLIGO O4', 'aLIGO design', 'A+', 'Adv. Virgo', 'KAGRA', 'ET-D', 'CE')
for name, post in (('GW150914-like', ARG.run), ('GW231123-like', ARG.run2)):
    A = at.get(post); T = A.T; t, g = T['t'], T['g']; u = A.ratio; Mf = A.P['Mf']; Mpre = Mf/u; Mw = ec.wall_mass(Mpre, A.z); a = T['a0']; rsp = -20.0
    q = lambda f: float(np.interp(f, g, t)); rs_w0 = ec.wall_rstar(Mpre, a, Mw); rse = float(T['rs_eq'][-1]); L = rse - rs_w0
    d0 = np.load(f'{A.pre}/echo_spectra.npz'); w0 = d0['omega']/(u if A.MAP.get('settled_is_remnant') else 1.0); I0 = d0['incident_psi4_spectrum_rstar_m20']*np.exp(1j*w0*T['profile']['t_shift']); tg = np.gradient(np.unwrap(np.angle(I0)), w0)
    t_thr = float(np.interp(T['mOm0'], w0, tg)); t1, t99 = q(0.01), q(0.99)
    o = dict(M_f_msun=Mpre, t1=t1, t99=t99, t_thr=t_thr, absorbed_at_thr=float(np.interp(t_thr, t, g)), layer=L, packet_len=t99 - t1, layer_over_packet=L/(t99 - t1))
    t_tail = t99 + (rsp - rse)                                                # Boyer-Lindquist (probe) time of E_tail, at r* = rse
    for lab, tt in (('front', t1), ('threshold', t_thr)):
        dt_ = tt + (rsp - rs_w0) - t_tail                                     # the slice reaches the surface this much later in Boyer-Lindquist time
        o[lab] = dict(dt_BL=dt_, drstar=L, spacelike=bool(L > abs(dt_)), lead_in_advanced_time=t99 - tt, meets_tail_within=(t99 - tt)/2, layer_left_settled=L - (t99 - tt)/2)
    # ---- (2) arrival variant against the default, on the spectra of the settled-hole run
    d = np.load(f'{post}/echo_spectra.npz'); wf, kf = d['omega'], d['k']; prm = A.prm; Mwp = ec.wall_mass(Mf, A.z)
    br = ec.backreaction_net(prm, Mf, A.chif, A.P['E_RD_phys_Msun']/Mf, prm['J_over_E_spectral'], 1.0, M_wall_msun=Mwp); kcs = br['kc']; rsw = br['rs_wall']; ue = -2*rsw
    W0 = d['R_wall']*np.exp(-2j*kf*prm['rstar_wall_M'])*d['sqrt_fin_over_fout']; first = d['echo_psi4_spectrum_equalE']*(1 - d['R_in_SN']*W0)*np.exp(2j*kf*(prm['rstar_wall_M'] - rsw))   # first reflection, default surface
    kcj, rswj, rse_ = A.walls(Mf, Mwp); sel = np.abs(kf) < 1.35*kcs; ww = wf[sel]; num = np.zeros(sel.sum(), complex)
    for j in range(len(A.t)): num += A.a[j]*A.dt*np.exp(1j*ww*A.t[j])*np.exp(-np.abs(ww - A.mOmj[j])/(2*A.THj[j]))*np.exp(-2j*(ww - A.mOm)*(rswj[j] - rse_))
    Barr = num/A.ap(ww); Bset = np.exp(-np.abs(kf[sel])/(2*A.TH))               # packet-weighted Boltzmann factor (with surface phase) at arrival; settled-hole Boltzmann factor
    Fv = np.zeros(len(wf), complex); Fv[sel] = Barr/Bset*ec.window(kf[sel], kcs).real; Fs = ec.window(kf, kcs).real.astype(complex)
    uu = np.arange(ue - 1400, ue + 1400, 1.0); dw = wf[1] - wf[0]
    def env(F):
        out = np.zeros(len(uu), complex); S = first*F*(-2/wf**2)
        for i in range(0, len(uu), 700): out[i:i+700] = (np.exp(-1j*np.outer(uu[i:i+700], wf)) @ S)*dw/(2*np.pi)
        return np.abs(out)
    def dip(e):
        best = 1.0
        for jj in [q_ for q_ in range(1, len(e) - 1) if e[q_] < e[q_-1] and e[q_] <= e[q_+1]]:
            L_, R_ = e[:jj].max(), e[jj:].max()
            if min(L_, R_) > 0.5*e.max(): best = min(best, e[jj]/min(L_, R_))
        return float(best)
    def snr(F, det):
        f = wf/(2*np.pi*Mf*MS); fP, SP = PS[det]; ok = (f > fP[0]) & (f < fP[-1]); return float(np.sqrt(np.trapezoid(np.abs(first*F*(-2/wf**2))[ok]**2/np.interp(f[ok], fP, SP), f[ok])))
    Ev, Es = env(Fv), env(Fs); inb = np.abs(kf[sel]) <= 1.3*kcs; rat = {dn: snr(Fv, dn)/snr(Fs, dn) for dn in DETS}
    o['variant'] = dict(peak_variant=float(Ev.max()), peak_default=float(Es.max()), peak_ratio=float(Ev.max()/Es.max()), dip_variant=dip(Ev), dip_default=dip(Es), snr_ratio=rat,
                        snr_ratio_min=min(rat.values()), snr_ratio_max=max(rat.values()), boltzmann_arrival_min=float(np.abs(Barr)[inb].min()), boltzmann_arrival_max=float(np.abs(Barr)[inb].max()),
                        boltzmann_arrival_k0=float(np.abs(Barr)[np.argmin(np.abs(kf[sel]))]), boltzmann_settled_edge=float(Bset[inb].min()), kc=float(kcs),
                        threshold_shift_kc=float((A.mOm - A.mOmj.min())/kcs if A.mOmj[0] < A.mOm else (A.mOm - A.mOmj.max())/kcs))
    OUT[name] = o
    print(f"{name}: M_f = {Mpre:.2f} Msun; layer L* = {L:.1f} M_f; packet 1%..99% at t = {t1:.1f}..{t99:.1f} M_f (length {t99 - t1:.1f} M_f, layer/packet {L/(t99 - t1):.1f}); threshold component at t = {t_thr:.1f} M_f ({100*o['absorbed_at_thr']:.0f}% absorbed)")
    for lab in ('front', 'threshold'):
        e = o[lab]; print(f"  {lab}: reaches the surface {e['dt_BL']:.1f} M_f of Boyer-Lindquist time after E_tail, at tortoise separation {e['drstar']:.1f} M_f -> spacelike: {e['spacelike']}; leads the tail by {e['lead_in_advanced_time']:.1f} M_f in advanced time; "
                      f"its reflection meets the tail within {e['meets_tail_within']:.1f} M_f of the surface, {e['layer_left_settled']:.0f} M_f of the layer are left")
    v = o['variant']; print(f"  arrival variant / default: peak {v['peak_variant']:.3e} / {v['peak_default']:.3e} = {v['peak_ratio']:.3f}; dip {v['dip_variant']:.3f} / {v['dip_default']:.3f}; SNR ratio {v['snr_ratio_min']:.3f}..{v['snr_ratio_max']:.3f}; "
                       f"Boltzmann factor in the band: arrival {v['boltzmann_arrival_min']:.3f}..{v['boltzmann_arrival_max']:.3f}, settled {v['boltzmann_settled_edge']:.3f}..1")
fd = ARG.figdir or os.path.join(ARG.run, 'figs'); json.dump(OUT, open(os.path.join(fd, 'arrival_reflection.json'), 'w'), indent=1, default=float); print('wrote', os.path.join(fd, 'arrival_reflection.json'))
