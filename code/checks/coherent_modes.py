"""Compare the paper's separate line powers with a complex mode reconstruction.
Local linearized resonances are a diagnostic, not complex-frequency Kerr roots.
Use a common Wiener inner product on the finite, nonzero survivor support.
"""
import json
import os
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

base = Path(os.environ.get('ECHO_PROJECT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, str(base / "code"))
import echo_common as ec

def read(dr, fn):
    return json.loads((dr / fn).read_text())

out = {"first_pass": {}, "common_grid_modes": []}
for name in ("V0", "GW231123"):
    dr = base / "runs" / name
    d = np.load(dr / "echo_spectra.npz")
    p = read(dr, "params_for_backreaction.json")
    w, k = d["omega"], d["k"]
    lp = d["R_in_SN"] * d["sqrt_fin_over_fout"] * d["R_wall"] * np.exp(-2j*k*p["rstar_wall_M"])
    first = d["echo_psi4_spectrum_equalE"] * (1-lp) * (-2/w**2)
    n = 1 << 19
    du = 2*np.pi/(n*(w[1]-w[0]))
    strain = abs(np.fft.fft(first, n))*(w[1]-w[0])/(2*np.pi)
    sel = np.arange(int(12000/du))
    j = sel[np.argmax(strain[sel])]
    out["first_pass"][name] = dict(first_peak=strain[j], first_time_M=j*du, full_train_peak=float(max(abs(d["h_echo_equalE"]))))
    P = read(dr, "params.json")
    cutoff = ec.backreaction_net(p,P["Mf"],p["chi_f"],P["E_RD_phys_Msun"]/P["Mf"],p["J_over_E_spectral"],M_wall_msun=ec.wall_mass(P["Mf"],P["redshift"]))["kc"]
    delay = -2*p["rstar_wall_M"]
    keep = abs(k)<1.3*cutoff
    t = delay+np.arange(-700.,701.)
    envelope = abs(np.exp(-1j*np.outer(t,w[keep])) @ (first[keep]*ec.window(k[keep],cutoff)))*(w[1]-w[0])/(2*np.pi)
    jl = np.argmax(np.where(t<delay,envelope,0))
    jr = np.argmax(np.where(t>delay,envelope,0))
    # Quadrature of the analytic linear-in-k spectrum, without assuming its closed-form transform.
    q = np.linspace(0,1.3,5001)
    sx = ec.window(q,1)
    peak_x = minimize_scalar(lambda x: -abs(np.trapezoid(q*sx*np.sin(x*q),q)),bounds=(1,3),method="bounded").x
    out["first_pass"][name].update(filtered_first_peak=float(max(envelope)), filtered_lobe_separation_M=float(t[jr]-t[jl]), linear_kernel_prediction_M=float(2*peak_x/cutoff))

RUN = sys.argv[1] if len(sys.argv) > 1 else "V0"   # run directory under runs/ (V0 = default, settled remnant; I0 = evaluation on the hole before absorption)
dr = base / "runs" / RUN
d = np.load(dr / "echo_spectra.npz")
p = read(dr, "params_for_backreaction.json")
P = read(dr, "params.json")
w0, k0 = d["omega"], d["k"]
threshold = w0[0]-k0[0]
R = CubicSpline(w0, d["R_in_SN"]*d["sqrt_fin_over_fout"])
T = CubicSpline(w0, d["T_SN_to_psi4inf"])
sq = CubicSpline(w0, d["sqrt_fin_over_fout"])
a_in = CubicSpline(w0, d["A_trans"]*d["incident_psi4_spectrum_rstar_m20"]*np.exp(1j*k0*p["rstar_ref_M"]))
ce = ec.ground_psd(*ec.GROUND["CE"], here=str(base/"code"))
for det, mass in [("CE", 300), ("DECIGO", 100000)]:
    br = ec.backreaction_net(p, mass, p["chi_f"], P["E_RD_phys_Msun"]/P["Mf"], p["J_over_E_spectral"])
    for dw in (2e-6, 5e-7):
        w = np.arange(.2505, .7495, dw)
        w = w[abs(w-threshold) < 1.3*br["kc"]]
        k = w-threshold
        W = np.exp(-abs(k)/(2*p["T_H_over_Minv"])-2j*k*br["rs_wall"])
        numerator = T(w)*W*sq(w)*a_in(w)*ec.window(k,br["kc"])
        f = w/(2*np.pi*mass*4.925491025543576e-6)
        psd = np.interp(f, *ce) if det=="CE" else ec.decigo_psd(f)
        wt = w**(-4)/psd
        def inner(x, y):
            return np.sum(np.conj(x)*y*wt)
        for phi in (0., np.pi/2, np.pi, 3*np.pi/2):
            loop = R(w)*W*np.exp(1j*phi)
            phase = np.angle(loop)
            N = numerator*np.exp(1j*phi)
            target = N/(1-loop)
            poles = []
            for j in np.flatnonzero((phase[:-1]<0)&(phase[1:]>=0)&(abs(loop[:-1])>.5)):
                if not 0 < j < len(w)-1:
                    continue
                deriv = -(loop[j+1]-loop[j-1])/(2*dw)
                pole = w[j]-(1-loop[j])/deriv
                if pole.real/(2*abs(pole.imag)) > 1e6:
                    continue # threshold: cannot assign a converged ordinary residue
                poles.append((N[j]/deriv)/(w-pole))
            total = np.sum(poles, axis=0)
            den = inner(target,target).real
            incoh = sum(inner(H,H).real for H in poles)
            coherent = inner(total,total).real
            out["common_grid_modes"].append(dict(det=det, dw=dw, phi_over_pi=phi/np.pi, ordinary_lines=len(poles), incoherent_over_signal=incoh/den, coherent_over_signal=coherent/den, interference_over_signal=(coherent-incoh)/den, residual_norm_over_signal=np.sqrt(inner(target-total,target-total).real/den)))
(Path(__file__).parent/("evidence/coherent_modes.json" if RUN == "V0" else f"evidence/coherent_modes_{RUN}.json")).write_text(json.dumps(out, indent=2))
