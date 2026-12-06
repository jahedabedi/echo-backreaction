import requests, certifi, os, h5py, numpy as np, json
# Measured H1/L1 noise spectra around GW231123 (input of net_normalisation_gw231123.py). Run from code/net_normalisation/.
HERE = os.path.dirname(os.path.abspath(__file__)); os.makedirs(os.path.join(HERE, 'gwosc'), exist_ok=True)
from scipy.signal import welch
GPS = 1384782888.7; out = {}
for det in ('H1', 'L1'):
    fn = f'{HERE}/gwosc/{det[0]}-{det}_GWOSC_O4a_4KHZ_R1-1384779776-4096.hdf5'
    if not os.path.exists(fn):
        u = f'https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/{os.path.basename(fn)}'
        with requests.get(u, timeout=600, verify=certifi.where(), stream=True) as r:
            r.raise_for_status()
            with open(fn + '.part', 'wb') as f:
                for c in r.iter_content(1 << 20): f.write(c)
        os.replace(fn + '.part', fn)
    with h5py.File(fn, 'r') as h:
        x = h['strain/Strain'][:]; t0 = h['strain/Strain'].attrs['Xstart']; dt = h['strain/Strain'].attrs['Xspacing']
    fs = 1/dt; t = t0 + np.arange(len(x))*dt; good = np.isfinite(x)
    # use 1024 s of finite data centred on the event (shifted if needed), exclude +-4 s around the merger from the estimate through the median
    sel = (t > GPS - 512) & (t < GPS + 512) & good; xs = x[sel]
    f, P = welch(xs, fs=fs, nperseg=int(8*fs), noverlap=int(4*fs), window='hann', average='median', detrend='constant')
    ok = (f >= 10) & (f <= 1700); np.savetxt(f'{HERE}/psd_{det}_GW231123.txt', np.c_[f[ok], np.sqrt(P[ok])], header=f'{det} ASD [1/sqrt(Hz)] from GWOSC O4a 4 kHz R1 strain, 1024 s centred on GPS {GPS} (GW231123_135430), Welch median, 8 s Hann segments, 50% overlap')
    out[det] = dict(file=os.path.basename(fn), size_MB=os.path.getsize(fn)/1e6, fs=float(fs), nan_frac_file=float(1 - good.mean()), n_used_s=float(sel.sum()/fs), asd_30=float(np.sqrt(np.interp(30, f, P))), asd_55=float(np.sqrt(np.interp(55, f, P))), asd_100=float(np.sqrt(np.interp(100, f, P))), asd_200=float(np.sqrt(np.interp(200, f, P))))
    print(det, out[det])
json.dump(out, open(f'{HERE}/psd_info.json', 'w'), indent=1)
d = np.loadtxt(f'{HERE}/../aLIGO_O4_high_asd.txt'); print('model O4 ASD at 30/55/100/200 Hz:', [float(np.interp(x_, d[:, 0], d[:, 1])) for x_ in (30, 55, 100, 200)])
