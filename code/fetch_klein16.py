#!/usr/bin/env python
"""Download the Klein et al. (2016) MBHB catalogues (pop3, Q3_nodelays, Q3_delays; ten 5-yr realisations each) from the
GWToolbox supporting-data record (S.-X. Yi and T.-Y. Cao, Zenodo, doi:10.5281/zenodo.17962656, CC-BY-4.0) without downloading
the full 870 MB archive: the zip central directory and the selected members are read with HTTP range requests."""
import os, io, sys, time, zipfile, argparse, requests
def get(url, tries=5, **kw):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=120, **kw); r.raise_for_status(); return r
        except requests.RequestException:
            if k == tries - 1: raise
            time.sleep(5*(k + 1))
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='../populations/klein16'); A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
rec = get('https://zenodo.org/api/records/17962656').json()
url = [f['links']['self'] for f in rec['files'] if f['key'] == 'Supplementary Materials.zip'][0]
class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0; self.size = int(get(url, headers={'Range': 'bytes=0-0'}).headers['Content-Range'].split('/')[-1])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off); return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b''
        end = min(self.pos + n, self.size) - 1
        b = get(self.url, headers={'Range': f'bytes={self.pos}-{end}'}).content; self.pos += len(b); return b
    def readinto(self, buf):
        b = self.read(len(buf)); buf[:len(b)] = b; return len(b)
zf = zipfile.ZipFile(io.BufferedReader(RemoteFile(url), buffer_size=1 << 20))
n = 0
for name in zf.namelist():
    for mo in ('pop3', 'Q3_nodelays', 'Q3_delays'):
        if f'/MBHs/{mo}/' in name and name.endswith('.out'):
            open(os.path.join(A.out, f"{mo}__{name.split('/')[-1]}"), 'wb').write(zf.read(name)); n += 1
print(f'{n} catalogue files -> {A.out}'); sys.exit(0 if n == 30 else 1)
