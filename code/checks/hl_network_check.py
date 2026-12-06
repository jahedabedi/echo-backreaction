"""Check of the Hanford-Livingston network response of echo_common.py against pycbc.detector (independent implementation of the antenna patterns).
Writes checks/evidence/hl_network.json.  Usage (from code/): python checks/hl_network_check.py"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import echo_common as ec
from pycbc.detector import Detector
N = ec.hl_network(); rng = np.random.default_rng(1); n = 2000; th = np.arccos(rng.uniform(-1, 1, n)); ph = rng.uniform(0, 2*np.pi, n); ps = rng.uniform(0, np.pi, n); F = ec.hl_patterns(th, ph, ps)
t0 = 1e9; dets = [Detector('H1'), Detector('L1')]; gmst = dets[0].gmst_estimate(t0); ra = (ph + gmst) % (2*np.pi); dec = np.pi/2 - th; err = 0.0; errg = 0.0
for i, d in enumerate(dets):
    fp, fc = np.array([d.antenna_pattern(float(a), float(b), float(c), t0) for a, b, c in zip(ra, dec, ps)]).T
    errg = max(errg, float(np.max(np.abs(fp**2 + fc**2 - F[i, 0]**2 - F[i, 1]**2))))            # polarisation-independent response (insensitive to the psi convention)
    err = max(err, float(min(np.max(np.abs(fp - F[i, 0])) + np.max(np.abs(fc - F[i, 1])), np.max(np.abs(fp - F[i, 0])) + np.max(np.abs(fc + F[i, 1])))))
w = N['samples']; c = rng.uniform(-1, 1, 400000); t_ = np.arccos(rng.uniform(-1, 1, 400000)); p_ = rng.uniform(0, 2*np.pi, 400000); s_ = rng.uniform(0, np.pi, 400000)
Fp = 0.5*(1 + np.cos(t_)**2)*np.cos(2*p_)*np.cos(2*s_) - np.cos(t_)*np.sin(2*p_)*np.sin(2*s_); Fx = 0.5*(1 + np.cos(t_)**2)*np.cos(2*p_)*np.sin(2*s_) + np.cos(t_)*np.sin(2*p_)*np.cos(2*s_); w1 = np.sqrt(Fp**2*((1 + c**2)/2)**2 + Fx**2*c**2)
sep = float(np.degrees(np.arccos(np.clip(np.dot(dets[0].location, dets[1].location)/np.linalg.norm(dets[0].location)/np.linalg.norm(dets[1].location), -1, 1))))
out = dict(W2_opt=N['W2_opt'], W_opt=N['W_opt'], g_opt_H_L=N['g_opt'], colatitude_deg=float(np.degrees(N['theta_opt'])), longitude_deg=float(np.degrees(N['phi_opt'])), HL_separation_deg=sep,
           max_abs_diff_response_vs_pycbc=errg, max_abs_diff_patterns_vs_pycbc=err, mean_w2_network=N['mean_w2'], mean_w2_single=float(np.mean(w1**2)), expected_mean_w2_single=4/25,
           expected_mean_w2_network=2*(4/25)/N['W2_opt'], median_w_network=float(np.median(w)), median_w_single=float(np.median(w1)), frac_w_gt_half_network=float(np.mean(w > 0.5)), frac_w_gt_half_single=float(np.mean(w1 > 0.5)),
           hl_combine_equal=float(ec.hl_combine(1.0, 1.0)), hl_combine_H_only=float(ec.hl_combine(1.0, 0.0)))
ev = Path(__file__).resolve().parent/'evidence'; ev.mkdir(exist_ok=True); json.dump(out, open(ev/'hl_network.json', 'w'), indent=1); print(json.dumps(out, indent=1))
