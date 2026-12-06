"""Re-run supplied TD evolution definitions for a Gaussian ingoing packet.
Two resolutions, Schwarzschild and Kerr, no IMR/qnm or catalogue dependencies.
"""
from pathlib import Path
import os
import json,types,time
import numpy as np
import sympy as sp
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq, least_squares
from sympy.physics.wigner import wigner_3j
BASE=Path(os.environ.get('ECHO_PROJECT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))); OUT=Path(__file__).resolve().parent
source=(BASE/'code/kerr_echo_pipeline.py').read_text()
def between(a,b): return source[source.index(a):source.index(b)]
P=json.loads((BASE/'runs/V0/params.json').read_text()); results=[]
for name,a in [('Schwarzschild',0.),('Kerr',P['chif'])]:
 for dr in [.1,.05]:
    start=time.monotonic(); rp=1+np.sqrt(1-a*a); rm=1-np.sqrt(1-a*a)
    g=dict(np=np,sp=sp,brentq=brentq,wigner_3j=wigner_3j,cumulative_trapezoid=cumulative_trapezoid,M=1.,a=a,m=2,s=-2,ELL=2,EMM=2,QUICK=False,rp=rp,rm=rm,OmH=a/(2*rp),wR=P['w220'][0],ARGS=types.SimpleNamespace(lam_omega=None,drs=dr,td_domain=[-100.,350.]))
    code=between('def rstar_of_r(rv):','rs_ph = rstar_of_r')+between('def cos_matrix(', '# ----------------------------------------------------------------------------------------------\n# 2.')+between('r, a_, M_, lam_', '# ringdown-shaped psi4 profile')+between('def spectrum(', 'RS_P = ARGS.probe_rstar')
    exec(compile(code,'supplied_pipeline_TD_definitions','exec'),g)
    rs=g['rs']; far=int(np.argmin(abs(rs-150))); hor=int(np.argmin(abs(rs+50))); sig=4.; w0=.6
    gauss=lambda v:np.exp(-(np.asarray(v)-6*sig)**2/(2*sig*sig)-1j*w0*(np.asarray(v)-6*sig))
    src,inc=g['make_injector'](60,gauss,'in'); data=g['evolve'](360,src=src,probes=(far,hor),inc_tot=inc)
    early = data['tp'] <= 300 + 1.e-8
    w,F=g['spectrum'](data['tp'][early],data['probes'][far][early]); _,H=g['spectrum'](data['tp'][early],data['probes'][hor][early]); ok=(w>.3)&(w<1); w=w[ok]; F=F[ok]; H=H[ok]
    eH=g['alpha_H'](w)*abs(H/rp)**2/w**2; eI=abs(F)**2/w**2; gam=eH/(eH+eI); rows=[]
    for q in [.4,.5,P['w220'][0],.6]:
       j=int(np.argmin(abs(w-q))); rows.append({'w':float(w[j]),'Gamma_td':float(gam[j])})
    r={'name':name,'dr':dr,'domain':[-100,350],'probe':-50,'extraction':150,'rows':rows,'elapsed_s':time.monotonic()-start,'finite':bool(np.isfinite(data['probes'][far]).all() and np.isfinite(data['probes'][hor]).all())};results.append(r)
    fits = []
    for start in [245,255,265,275]:
        use=(data['tp']>=start)&(data['tp']<=start+40)
        tt=data['tp'][use]-start
        h=data['probes'][far][use]; h=h/max(abs(h))
        def residual(par):
            mode=np.exp((-par[1]-1j*par[0])*tt)
            diff=h-mode*np.vdot(mode,h)/np.vdot(mode,mode)
            return np.r_[diff.real,diff.imag]
        # A complex RW/Teukolsky signal can also contain its counterrotating branch.
        fit=least_squares(residual,[.5,.08]); fits.append(dict(t0=start,w=fit.x[0],damping=fit.x[1],relerr=np.linalg.norm(fit.fun)/np.linalg.norm(h)))
    r['freely_scattered_far_wave_fit']=fits
    print(json.dumps(r),flush=True);(OUT/'td_solver.json').write_text(json.dumps(results,indent=2))
