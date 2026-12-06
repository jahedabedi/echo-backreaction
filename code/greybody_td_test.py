#!/usr/bin/env python
"""
greybody_td_test.py -- time-domain vs frequency-domain Kerr greybody factor (Appendix D).
A Gaussian l=m=2 packet is injected inward at r* = --rs-inj and scattered off the barrier with the 1+1 Teukolsky solver of
kerr_echo_pipeline.py (same equations, frozen spheroidal eigenvalue lambda(Re w_220)).  The frequency-resolved greybody factor
Gamma_TD(w) = dE_H/dw / (dE_H/dw + dE_inf/dw) is compared with the frequency-domain Gamma_FD(w) of the pipeline's barrier()
(exact lambda(w)) and with Gamma_FD evaluated at the frozen lambda (isolates the angular approximation).
Re-uses the solver definitions of kerr_echo_pipeline.py (sections 1-3, without running the stage-2 scan or the barrier grid).
Usage (from code/):  python greybody_td_test.py --drs 0.05 --td-domain -150 350 --far 150 --sig 4 --T 300 --tag C0
"""
import sys, os, json, argparse, time
HERE = os.path.dirname(os.path.abspath(__file__))
tp_ = argparse.ArgumentParser(add_help=False)
tp_.add_argument('--far', type=float, default=150.0); tp_.add_argument('--hor', type=float, default=-100.0); tp_.add_argument('--sig', type=float, default=4.0)
tp_.add_argument('--w0', type=float, default=0.6); tp_.add_argument('--rs-inj', type=float, default=60.0); tp_.add_argument('--T', type=float, default=300.0)
tp_.add_argument('--tag', default='C0'); tp_.add_argument('--res', default='../runs/greybody_td')
TA = tp_.parse_known_args()[0]
src_lines = open(os.path.join(HERE, 'kerr_echo_pipeline.py')).read().splitlines(True)
def upto(marker, start=0):
    for i in range(start, len(src_lines)):
        if src_lines[i].startswith(marker): return i
    raise RuntimeError(marker)
i2 = upto('i_far = np.argmin'); i3 = upto('# 3. Frequency-domain Teukolsky'); i4 = upto('_bdw = ARGS.barrier_dw')
sys.argv = [sys.argv[0], '--out', TA.res] + sys.argv[1:]          # pipeline options (--drs, --td-domain) are parsed by the pipeline code
code = ''.join(src_lines[:i2]) + ''.join(src_lines[i3-1:i4])
os.chdir(HERE); g = {'__name__': 'pipeline_defs', '__file__': os.path.join(HERE, 'kerr_echo_pipeline.py')}; exec(compile(code, 'kerr_echo_pipeline.py[defs]', 'exec'), g)
np = g['np']; rs = g['rs']; drs = g['drs']
def gauss_packet(w0, sig_t, t_c): return lambda v: np.exp(-(np.asarray(v, float) - t_c)**2/(2*sig_t**2) - 1j*w0*(np.asarray(v, float) - t_c))
i_far = int(np.argmin(np.abs(rs - TA.far))); i_hor = int(np.argmin(np.abs(rs - TA.hor)))
src, inc = g['make_injector'](TA.rs_inj, gauss_packet(TA.w0, TA.sig, 6*TA.sig), 'in')
t0 = time.time(); run = g['evolve'](TA.T, src=src, probes=(i_far, i_hor), inc_tot=inc); trun = time.time() - t0
tp = run['tp']; Pf = run['probes'][i_far]; Ph = run['probes'][i_hor]
w, Sf = g['spectrum'](tp, Pf); _, Sh = g['spectrum'](tp, Ph); ok = (w > 0.3) & (w < 1.0); w = w[ok]; Sf = Sf[ok]; Sh = Sh[ok]
dEinf = np.abs(Sf)**2/w**2/(4*np.pi); dEH = g['alpha_H'](w)*np.abs(Sh/g['rp'])**2/(4*np.pi*w**2)
G_td = dEH/(dEH + dEinf)
wq = np.array([0.40, 0.45, 0.50, 0.525, 0.545, 0.565, 0.60, 0.70]); out = dict(tag=TA.tag, drs=float(drs), rs_domain=[float(rs[0]), float(rs[-1])], far=float(rs[i_far]), hor=float(rs[i_hor]),
                                                                        sig_t=TA.sig, w0=TA.w0, T=TA.T, run_s=trun, lamR=float(g['lamR']), rows=[])
lam_of_w = g['lam_of_w']; lamR = g['lamR']
for x in wq:
    j = int(np.argmin(np.abs(w - x))); b = g['barrier'](float(w[j]))
    g['lam_of_w'] = lambda ww, _l=lamR: _l                                # frozen-lambda FD greybody (same equation as the TD solver)
    try: bfz = g['barrier'](float(w[j]))
    finally: g['lam_of_w'] = lam_of_w
    out['rows'].append(dict(w=float(w[j]), G_td=float(G_td[j]), G_fd=float(b['Gamma']), G_fd_frozen=float(bfz['Gamma']), spec_rel=float(np.abs(Sh[j])/np.abs(Sh).max())))
os.makedirs(TA.res, exist_ok=True); json.dump(out, open(f'{TA.res}/{TA.tag}.json', 'w'), indent=1)
print(f"{TA.tag}: drs={drs} domain={rs[0]:.0f}..{rs[-1]:.0f} far={rs[i_far]:.1f} hor={rs[i_hor]:.1f} sig_t={TA.sig} T={TA.T}  ({trun:.0f}s)")
for r_ in out['rows']: print(f"  Mw={r_['w']:.4f}  G_TD={r_['G_td']:.4f}  G_FD={r_['G_fd']:.4f}  G_FD(frozen lambda)={r_['G_fd_frozen']:.4f}  |S_hor| rel {r_['spec_rel']:.2e}")
