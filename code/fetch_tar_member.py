#!/usr/bin/env python
"""Extract a few members from a large .tar.gz on a web server without storing the archive: the file is fetched in consecutive byte ranges
(a small pool of parallel connections, consumed in order), gunzipped and un-tarred on the fly; only members whose name contains one of the given
substrings are written to disk, every member name and size is logged, and the download stops when all substrings have been found.
usage: fetch_tar_member.py URL TOTAL_BYTES OUTDIR SUBSTRING [SUBSTRING ...]   (env: NPAR, CHUNK_MB, MAX_MEMBER_GB, MIN_MBS)

Used here for the LVK population result files behind populations/gwtc5 and populations/gwtc4 (Zenodo record 20292639, doi:10.5281/zenodo.20292639,
data release of 'GWTC-5.0: Population Properties of Merging Compact Binaries', arXiv:2605.27226):
  GWTC-5.0 Default BBH model (727 MB member of the 25.03 GB popsummary_files.tar.gz, reached after 9.5 GB; md5 of the member 97f1f4bf4490688b85fd89dd05446dca):
    NPAR=8 CHUNK_MB=16 MAX_MEMBER_GB=6 MIN_MBS=0.6 python fetch_tar_member.py https://zenodo.org/api/records/20292639/files/popsummary_files.tar.gz/content 25027460133 gwtc5_dl \
        gwtc5_updated_default_mmax_mass_TwoPeakBrokenPowerLawSmoothedMassDistribution_redshift_PowerLawRedshift
  GWTC-4.0 Default BBH model (342 MB member of the 352 MB GWTC-4.0-aux.tar.gz of the same record; the file belongs to the GWTC-4.0 release, Zenodo record 16911563):
    python fetch_tar_member.py https://zenodo.org/api/records/20292639/files/GWTC-4.0-aux.tar.gz/content 352298924 gwtc4_dl BrokenPowerLawTwoPeaks_GaussianComponentSpins_PowerLawRedshift
then: python extract_gwtc_hyper.py <member.h5> ../populations/gwtc5/default_bbh_hyperposterior.npz checks/evidence/gwtc5_default_bbh_check.json
A single connection to Zenodo is slow, hence the parallel byte ranges; a range slower than MIN_MBS is dropped and requested again."""
import sys, os, time, tarfile, collections
from concurrent.futures import ThreadPoolExecutor
import requests, certifi
url, total, outdir, pats = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
NPAR = int(os.environ.get('NPAR', '6')); CHUNK = int(os.environ.get('CHUNK_MB', '48')) << 20; MAXM = float(os.environ.get('MAX_MEMBER_GB', '8'))*1e9; MIN_MBS = float(os.environ.get('MIN_MBS', '0.5'))
os.makedirs(outdir, exist_ok=True); T0 = time.time()
def fetch(a, b):
    """one byte range; a connection slower than MIN_MBS (after 6 s) is dropped and the range requested again"""
    for k in range(60):
        r = None
        try:
            t0 = time.time(); buf = bytearray(); r = requests.get(url, headers={'Range': f'bytes={a}-{b}'}, timeout=(20, 20), verify=certifi.where(), stream=True)
            if r.status_code != 206: raise RuntimeError(f'status {r.status_code}')
            for ch in r.iter_content(1 << 17):
                buf += ch; el = time.time() - t0
                if el > 6 and len(buf)/el < MIN_MBS*1e6: raise RuntimeError(f'slow ({len(buf)/el/1e6:.2f} MB/s)')
            if len(buf) == b - a + 1: return bytes(buf)
            raise RuntimeError(f'short read {len(buf)}')
        except Exception as e:
            if k >= 3: print(f'  retry {k} for {a}-{b}: {repr(e)[:100]}', flush=True)
            time.sleep(min(30, 0.5 + k))
        finally:
            if r is not None: r.close()
    raise RuntimeError(f'range {a}-{b} failed')
class Reader:
    def __init__(self):
        self.pool = ThreadPoolExecutor(NPAR); self.futs = collections.deque(); self.nxt = 0; self.cur = memoryview(b''); self.off = 0; self.done = 0; self.lastlog = 0
    def _more(self):
        while len(self.futs) < NPAR and self.nxt < total:
            a = self.nxt; b = min(a + CHUNK, total) - 1; self.futs.append(self.pool.submit(fetch, a, b)); self.nxt = b + 1
        if not self.futs: return False
        self.cur = memoryview(self.futs.popleft().result()); self.off = 0; return True
    def read(self, n=-1):
        out = []
        while n != 0:
            if self.off >= len(self.cur) and not self._more(): break
            k = len(self.cur) - self.off if n < 0 else min(n, len(self.cur) - self.off); out.append(bytes(self.cur[self.off:self.off + k])); self.off += k; self.done += k
            if n > 0: n -= k
        if self.done - self.lastlog > 1 << 30:
            self.lastlog = self.done; el = time.time() - T0; print(f'  {self.done/1e9:6.2f} of {total/1e9:.2f} GB read, {el/60:5.1f} min, {self.done/1e6/el:5.1f} MB/s', flush=True)
        return b''.join(out)
rd = Reader(); found = set(); lst = open(os.path.join(outdir, 'tar_listing.txt'), 'w')
with tarfile.open(fileobj=rd, mode='r|gz') as tf:
    for m in tf:
        lst.write(f'{m.size:14d}  {m.name}\n'); lst.flush()
        hit = [p for p in pats if p in m.name]
        if m.isfile() and hit:
            if m.size > MAXM: print(f'SKIP (too large, {m.size/1e9:.1f} GB): {m.name}', flush=True); found.update(hit); continue
            dst = os.path.join(outdir, os.path.basename(m.name)); src = tf.extractfile(m)
            with open(dst + '.part', 'wb') as f:
                while True:
                    blk = src.read(1 << 20)
                    if not blk: break
                    f.write(blk)
            os.replace(dst + '.part', dst); found.update(hit); print(f'EXTRACTED {m.name} ({m.size/1e6:.1f} MB) after {rd.done/1e9:.2f} GB, {(time.time() - T0)/60:.1f} min', flush=True)
        if len(found) == len(pats): break
print(f'done: found {sorted(found)} of {pats}; read {rd.done/1e9:.2f} GB in {(time.time() - T0)/60:.1f} min', flush=True); os._exit(0 if len(found) == len(pats) else 3)
