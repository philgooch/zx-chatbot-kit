"""Step 8 (48K, optional): ask the emulated 48K Spectrum questions and check it gives exactly the answers the
Python integer model gives, token for token. Run from the 48k folder.
Usage: python3 test/chk48.py CONFIG '["who are you?", "hello"]'      (needs SkoolKit and NAME48.z80)"""
import sys, os, json, glob; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from emu48 import *; import emu48
from int48 import LI, pygen
from model48 import load_fp
cfg = json.load(open(sys.argv[1])); SNAP = cfg['name'] + '48.z80'
_, VOC, _, _ = load_fp(); V = len(VOC.v)
def tidy(ids):
    s = ''
    for i in ids:
        if i < 5: continue
        w = VOC.v[i]; s += w if (w in '.,;?!-' or s.endswith('-')) else ' ' + w
    return s.strip()
def ask(q, seed):
    m = M(SNAP); m.wr(sym['auto'], [1]); m.wr(sym['seed'], [seed & 255, seed >> 8]); b = q.encode(); m.wr(sym['dfln'], [len(b)]); m.wr(sym['dflt'], b)
    m.to('gen', 20); n = m.rd(sym['ntoks'])[0]; out = list(np.frombuffer(m.rd(sym['TOKS'], 2 * n), '<u2').astype(int)); t = 0
    while True:
        m.step(); T1 = m.r[emu48.T]
        if not m.go(sym['gen'], 30): break
        t += (m.r[emu48.T] - T1) / 3546900
        if m.rd(sym['pos'])[0] >= n: out.append(int.from_bytes(m.rd(sym['tok'], 2), 'little'))
    m.go(sym['done1'], 30); return m, out, n, t
if __name__ == '__main__':
    im = LI(torch.load(sorted(glob.glob('q48_*.pt'))[-1]), json.load(open('units48.json')), temp=cfg.get('temperature', .3)); ok = True
    for i, q in enumerate(json.loads(sys.argv[2])):
        sd = 1000 + 97 * i; m, z, n, t = ask(q, sd); p = pygen(im, z[:n], sd, V)
        same = z[:n] == [1] + VOC.enc(q) + [3] and z == p[:len(z)] and len(p) - len(z) <= 1; ok &= same
        print('Q:', q, '| matches Python:', same, '| %.1f s a token, %.1f minutes on a real Spectrum' % (t / max(1, len(z) - n), t / 60))
        print('A:', tidy(z[n:]))
    print('ALL MATCH' if ok else 'MISMATCH')
